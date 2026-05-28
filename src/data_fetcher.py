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

def fetch_stock_data(ticker: str, period: str = "60d", interval: str = "1h", force_yf: bool = False) -> pd.DataFrame:
    """
    Fetches historical stock data.
    Tries Angel One SmartAPI first, fallbacks to yfinance on failure or if force_yf is True.
    """
    if not force_yf:
        logger.info(f"Attempting to fetch data from Angel One for {ticker}...")
        # 1. Clean ticker name from yfinance format (e.g. RELIANCE.NS -> RELIANCE)
        angel_ticker = ticker.split('.')[0] if '.' in ticker else ticker
        token = get_token_info(angel_ticker, "NSE")
        
        client = None
        if token:
            client = get_smartapi_client()
            
        if client:
            angel_interval = _map_interval(interval)
            from_date_str, to_date_str = _parse_period_to_dates(period)
            
            request_params = {
                "exchange": "NSE",
                "symboltoken": token,
                "interval": angel_interval,
                "fromdate": from_date_str,
                "todate": to_date_str
            }
            
            try:
                import time
                time.sleep(0.5) # Throttle Angel One requests
                response = client.getCandleData(request_params)
                if response and response.get('status') and response.get('data'):
                    data = response['data']
                    df_new = pd.DataFrame(data, columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
                    df_new['Datetime'] = pd.to_datetime(df_new['Datetime'], utc=True)
                    df_new.set_index('Datetime', inplace=True)
                    df_new.sort_index(inplace=True)
                    logger.info(f"Fetched {len(df_new)} rows from Angel One API.")
                    
                    # Fetch context data and merge (existing logic)
                    return _add_market_context(df_new, period, interval)
                else:
                    logger.warning(f"Angel API returned no data: {response}")
            except Exception as e:
                logger.error(f"Angel One getCandleData failed: {e}")

    # FALLBACK TO YFINANCE
    # Indian stocks need .NS suffix for yfinance
    yf_ticker = f"{ticker}.NS" if "." not in ticker else ticker
    logger.info(f"Fetching data from yfinance for {yf_ticker}...")
    try:
        df_yf = yf.Ticker(yf_ticker).history(period=period, interval=interval)
        if df_yf.empty:
            return pd.DataFrame()
            
        df_yf = df_yf.reset_index()
        if 'Datetime' not in df_yf.columns and 'Date' in df_yf.columns:
            df_yf.rename(columns={'Date': 'Datetime'}, inplace=True)
            
        df_yf['Datetime'] = pd.to_datetime(df_yf['Datetime'], utc=True)
        df_yf.set_index('Datetime', inplace=True)
        
        # Ensure column names match
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        df_yf = df_yf[cols]
        
        return _add_market_context(df_yf, period, interval)
    except Exception as e:
        logger.error(f"yfinance fetch failed: {e}")
        return pd.DataFrame()

_MARKET_CONTEXT_CACHE = {}

def _add_market_context(df_new: pd.DataFrame, period: str, interval: str) -> pd.DataFrame:
    """Helper to add VIX and Index context to a DataFrame, with caching."""
    logger.info("Adding market context data...")
    is_indian = True 
    vix_ticker = "^INDIAVIX" if is_indian else "^VIX"
    index_ticker = "^NSEI" if is_indian else "SPY"
    
    cache_key = f"{period}_{interval}"
    now = datetime.now()
    
    try:
        # Use cache if less than 5 minutes old
        if cache_key in _MARKET_CONTEXT_CACHE and (now - _MARKET_CONTEXT_CACHE[cache_key]['time']).total_seconds() < 300:
            vix = _MARKET_CONTEXT_CACHE[cache_key]['vix']
            spy = _MARKET_CONTEXT_CACHE[cache_key]['spy']
        else:
            vix = yf.Ticker(vix_ticker).history(period=period, interval=interval)
            spy = yf.Ticker(index_ticker).history(period=period, interval=interval)
            _MARKET_CONTEXT_CACHE[cache_key] = {'vix': vix, 'spy': spy, 'time': now}
        
        # Force consistent datetime precision to seconds
        df_new.index = pd.to_datetime(df_new.index, utc=True).astype('datetime64[s, UTC]')
        
        if not vix.empty:
            if vix.index.tz is None: vix.index = vix.index.tz_localize('UTC')
            else: vix.index = vix.index.tz_convert('UTC')
            vix_close = vix[['Close']].rename(columns={'Close': 'VIX_Close'})
            vix_close.index = pd.to_datetime(vix_close.index, utc=True).astype('datetime64[s, UTC]')
            
            df_new = pd.merge_asof(df_new.sort_index(), vix_close.sort_index(), left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta('4h'))
        else:
            df_new['VIX_Close'] = 0.0
            
        if not spy.empty:
            if spy.index.tz is None: spy.index = spy.index.tz_localize('UTC')
            else: spy.index = spy.index.tz_convert('UTC')
            spy_data = spy[['Close']].rename(columns={'Close': 'SPY_Close'})
            spy_data['SPY_Return'] = spy_data['SPY_Close'].pct_change()
            spy_data.index = pd.to_datetime(spy_data.index, utc=True).astype('datetime64[s, UTC]')
            
            df_new = pd.merge_asof(df_new.sort_index(), spy_data.sort_index(), left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta('4h'))
        else:
            df_new['SPY_Close'] = 0.0
            df_new['SPY_Return'] = 0.0
            
        df_new['VIX_Close'] = df_new['VIX_Close'].ffill().bfill()
        df_new['SPY_Close'] = df_new['SPY_Close'].ffill().bfill()
        df_new['SPY_Return'] = df_new['SPY_Return'].fillna(0.0)
    except Exception as e:
        logger.error(f"Error merging context data: {e}")
        
    return df_new.reset_index()

if __name__ == "__main__":
    df = fetch_stock_data("RELIANCE.NS", period="5d", interval="1h")
    print(df.head())
    print("Total Rows:", len(df))
