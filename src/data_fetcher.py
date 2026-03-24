import os
import yfinance as yf
import pandas as pd
import logging
from datetime import datetime, timedelta, timezone
import pytz
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from SmartApi import SmartConnect

from src.utils import get_smartapi_client, get_token_info

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_news_sentiment(ticker: str) -> float:
    """Fetches recent news for a ticker using yfinance and calculates average sentiment"""
    logger.info(f"Fetching recent news sentiment for {ticker}...")
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return 0.0
            
        analyzer = SentimentIntensityAnalyzer()
        compound_scores = []
        for item in news:
            title = item.get('title', '')
            if title:
                score = analyzer.polarity_scores(title)['compound']
                compound_scores.append(score)
        
        avg_sentiment = sum(compound_scores) / len(compound_scores) if compound_scores else 0.0
        return avg_sentiment
    except Exception as e:
        logger.error(f"Error fetching news sentiment for {ticker}: {e}")
        return 0.0

def _map_interval(interval: str) -> str:
    """Map yfinance intervals to Angel One SmartAPI intervals."""
    mapping = {
        "1m": "ONE_MINUTE",
        "5m": "FIVE_MINUTE",
        "15m": "FIFTEEN_MINUTE",
        "30m": "THIRTY_MINUTE",
        "1h": "ONE_HOUR",
        "1d": "ONE_DAY"
    }
    return mapping.get(interval, "ONE_HOUR")

def _parse_period_to_dates(period: str):
    """Map yfinance period like '60d' to fromdate and todate."""
    now = datetime.now()
    days = 60
    if period.endswith('d'):
        days = int(period.replace('d', ''))
    elif period.endswith('mo'):
        days = int(period.replace('mo', '')) * 30
    elif period.endswith('y'):
        days = int(period.replace('y', '')) * 365
        
    from_date = now - timedelta(days=days)
    # Format: "year-month-day hours:minutes"
    return from_date.strftime("%Y-%m-%d %H:%M"), now.strftime("%Y-%m-%d %H:%M")

def fetch_stock_data(ticker: str, period: str = "60d", interval: str = "1h") -> pd.DataFrame:
    """
    Fetches historical stock data using Angel One SmartAPI instead of yfinance.
    Returns: DataFrame with Open, High, Low, Close, Volume and Datetime index in UTC.
    """
    logger.info(f"Fetching data from Angel One for {ticker} for {period} with interval {interval}...")
    
    # 1. Clean ticker name from yfinance format (e.g. RELIANCE.NS -> RELIANCE)
    angel_ticker = ticker.split('.')[0] if '.' in ticker else ticker
    token = get_token_info(angel_ticker, "NSE")
    
    if not token:
        logger.error(f"Could not find Angel One token for {angel_ticker}. Returning empty DataFrame.")
        return pd.DataFrame()
        
    client = get_smartapi_client()
    if not client:
        logger.error("SmartAPI Client initialization failed. Returning empty DataFrame.")
        return pd.DataFrame()

    angel_interval = _map_interval(interval)
    from_date_str, to_date_str = _parse_period_to_dates(period)
    
    request_params = {
        "exchange": "NSE",
        "symboltoken": token,
        "interval": angel_interval,
        "fromdate": from_date_str,
        "todate": to_date_str
    }
    
    df_new = pd.DataFrame()
    try:
        response = client.getCandleData(request_params)
        if response and response.get('status') and response.get('data'):
            data = response['data']
            # Data format: [timestamp, open, high, low, close, volume]
            df_new = pd.DataFrame(data, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
            
            # SmartAPI returns timestamp string like "2024-03-21T09:15:00+05:30"
            df_new['Datetime'] = pd.to_datetime(df_new['Datetime'], utc=True)
            df_new.set_index('Datetime', inplace=True)
            df_new.sort_index(inplace=True)
            logger.info(f"Fetched {len(df_new)} rows from Angel One API.")
        else:
            logger.warning(f"Angel API returned no data or error: {response}")
    except Exception as e:
        logger.error(f"Angel One getCandleData failed: {e}")
        
    if df_new.empty:
        return df_new
        
    # Standardize features for model compatibility (yfinance adds these by default)
    df_new['Dividends'] = 0.0
    df_new['Stock Splits'] = 0.0
    
    # Fetch Market Context (VIX & SPY) using yfinance since they are international indices
    logger.info("Fetching market context data using yfinance...")
    is_indian = True  # We are assuming NSE for this bot
    vix_ticker = "^INDIAVIX" if is_indian else "^VIX"
    index_ticker = "^NSEI" if is_indian else "SPY"
    
    try:
        # Use a slightly longer period for context to ensure we have data for ffill
        context_period = "max" if period in ["1d", "5d", "7d"] else period
        vix = yf.Ticker(vix_ticker).history(period=context_period, interval=interval)
        spy = yf.Ticker(index_ticker).history(period=context_period, interval=interval)
        
        # Fallback for India VIX (sometimes flaky on yfinance for small intervals)
        if vix.empty and is_indian:
            logger.warning(f"Failed to fetch {vix_ticker} for interval {interval}. Falling back to daily VIX.")
            vix = yf.Ticker(vix_ticker).history(period=context_period, interval="1d")
            
        if not vix.empty:
            if vix.index.tz is None: vix.index = vix.index.tz_localize('UTC')
            else: vix.index = vix.index.tz_convert('UTC')
            vix_close = vix[['Close']].rename(columns={'Close': 'VIX_Close'})
            # Increase tolerance to 1 day to ensure we catch the last available VIX even on weekends/holidays
            df_new = pd.merge_asof(df_new.sort_index(), vix_close.sort_index(), left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta('1d'))
        else:
            df_new['VIX_Close'] = 0.0 # Default to 0 if everything fails
            
        if not spy.empty:
            if spy.index.tz is None: spy.index = spy.index.tz_localize('UTC')
            else: spy.index = spy.index.tz_convert('UTC')
            spy_data = spy[['Close']].rename(columns={'Close': 'SPY_Close'})
            spy_data['SPY_Return'] = spy_data['SPY_Close'].pct_change()
            df_new = pd.merge_asof(df_new.sort_index(), spy_data.sort_index(), left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta('1d'))
        else:
            df_new['SPY_Close'] = 0.0
            df_new['SPY_Return'] = 0.0
            
        df_new['VIX_Close'] = df_new['VIX_Close'].ffill().fillna(0.0)
        df_new['SPY_Close'] = df_new['SPY_Close'].ffill().fillna(0.0)
        df_new['SPY_Return'] = df_new['SPY_Return'].fillna(0.0)
    except Exception as e:
        logger.error(f"Error merging yfinance context data: {e}. Returning bare df.")
        if 'VIX_Close' not in df_new.columns: df_new['VIX_Close'] = 0.0
        if 'SPY_Close' not in df_new.columns: df_new['SPY_Close'] = 0.0
        if 'SPY_Return' not in df_new.columns: df_new['SPY_Return'] = 0.0
        
    # Reset index to match previous behavior
    df = df_new.reset_index()
    return df

if __name__ == "__main__":
    df = fetch_stock_data("RELIANCE.NS", period="5d", interval="1h")
    print(df.head())
    print("Total Rows:", len(df))
