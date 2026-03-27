import os
import yfinance as yf
import pandas as pd
import logging
from datetime import datetime, timedelta, timezone
import pytz
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from SmartApi import SmartConnect

from src.utils import get_smartapi_client, get_token_info, get_now_ist, _API_LOCK
import time

# Resolve Mac-specific segmentation faults for scientific libraries
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

# Global VADER Analyzer singleton
_VADER_ANALYZER = None

def fetch_news_sentiment(ticker: str) -> float:
    """Fetches recent news for a ticker using yfinance and calculates average sentiment"""
    logger.info(f"Fetching recent news sentiment for {ticker}...")
    global _VADER_ANALYZER
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        if not news:
            return 0.0
            
        if _VADER_ANALYZER is None:
            _VADER_ANALYZER = SentimentIntensityAnalyzer()
            
        compound_scores = []
        for item in news:
            title = item.get('title', '')
            if title:
                score = _VADER_ANALYZER.polarity_scores(title)['compound']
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
    now = get_now_ist()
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
        with _API_LOCK:
            response = client.getCandleData(request_params)
            time.sleep(0.2) # Extra buffer for rate limit safety
            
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
    
    # Fetch Market Context (VIX & Nifty) using SmartAPI for zero-latency
    logger.info("Fetching market context data using SmartAPI (Zero-Latency)...")
    
    context_assets = {
        "VIX_Close": {"symbol": "India VIX", "token": "99926017"},
        "SPY_Close": {"symbol": "Nifty 50", "token": "99926000"} # Using Nifty 50 as the direct local index
    }
    
    for col_name, info in context_assets.items():
        try:
            ctx_params = {
                "exchange": "NSE",
                "symboltoken": info["token"],
                "interval": angel_interval,
                "fromdate": from_date_str,
                "todate": to_date_str
            }
            with _API_LOCK:
                res = client.getCandleData(ctx_params)
                time.sleep(0.2)
                
            if res and res.get('status') and res.get('data'):
                ctx_df = pd.DataFrame(res['data'], columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])
                ctx_df['Datetime'] = pd.to_datetime(ctx_df['Datetime'], utc=True)
                ctx_df.set_index('Datetime', inplace=True)
                
                # Take only the Close column
                ctx_close = ctx_df[['Close']].rename(columns={'Close': f"{col_name}_Val"})
                
                # Merge into main df
                df_new = pd.merge_asof(
                    df_new.sort_index(), 
                    ctx_close.sort_index(), 
                    left_index=True, 
                    right_index=True, 
                    direction='backward', 
                    tolerance=pd.Timedelta('1d')
                )
                
                # Rename to final column names and calculate returns for SPY (Index)
                df_new[col_name] = df_new[f"{col_name}_Val"]
                if col_name == "SPY_Close":
                    df_new['SPY_Return'] = df_new[col_name].pct_change().fillna(0.0)
                
                # Cleanup temporary column
                df_new.drop(columns=[f"{col_name}_Val"], inplace=True)
            else:
                logger.warning(f"SmartAPI failed to fetch {info['symbol']}. Defaulting to 0.0.")
                df_new[col_name] = 0.0
                if col_name == "SPY_Close": df_new['SPY_Return'] = 0.0
        except Exception as e:
            logger.error(f"Error merging SmartAPI context data for {info['symbol']}: {e}")
            df_new[col_name] = 0.0
            if col_name == "SPY_Close": df_new['SPY_Return'] = 0.0

    df_new['VIX_Close'] = df_new['VIX_Close'].ffill().fillna(0.0)
    df_new['SPY_Close'] = df_new['SPY_Close'].ffill().fillna(0.0)
    df_new['SPY_Return'] = df_new['SPY_Return'].fillna(0.0)
        
    # Reset index to match previous behavior
    df = df_new.reset_index()
    return df

if __name__ == "__main__":
    df = fetch_stock_data("RELIANCE.NS", period="5d", interval="1h")
    print(df.head())
    print("Total Rows:", len(df))
