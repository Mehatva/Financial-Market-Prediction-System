import os
import yfinance as yf
import pandas as pd
import logging
from datetime import datetime, timedelta, timezone
import pytz
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.utils import get_kotak_client, get_token_info

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(__file__), 'data_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_news_sentiment(ticker: str) -> float:
    """Returns neutral baseline sentiment without hitting unstable external news APIs."""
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

def _get_tv_interval(interval: str):
    """Maps a timeframe string to a TvDatafeed Interval enum."""
    from tvDatafeed import Interval
    interval_map = {
        "1m": Interval.in_1_minute,
        "5m": Interval.in_5_minute,
        "15m": Interval.in_15_minute,
        "30m": Interval.in_30_minute,
        "1h": Interval.in_1_hour,
        "1d": Interval.in_daily
    }
    return interval_map.get(interval, Interval.in_1_hour)

def _fetch_tv_series(symbol: str, exchange: str, interval: str, n_bars: int) -> pd.DataFrame:
    """Fetches OHLCV history from TradingView and normalizes columns and UTC index."""
    from tvDatafeed import TvDatafeed
    tv = TvDatafeed()
    df_tv = tv.get_hist(symbol=symbol, exchange=exchange, interval=_get_tv_interval(interval), n_bars=n_bars)
    if df_tv is None or df_tv.empty:
        return pd.DataFrame()
    df_tv = df_tv.reset_index()
    df_tv.rename(columns={'datetime': 'Datetime', 'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
    df_tv['Datetime'] = pd.to_datetime(df_tv['Datetime'], utc=True)
    df_tv.set_index('Datetime', inplace=True)
    return df_tv[['Open', 'High', 'Low', 'Close', 'Volume']]

def fetch_stock_data(ticker: str, period: str = "60d", interval: str = "1h", force_yf: bool = False) -> pd.DataFrame:
    """
    Fetches historical stock data.
    Tries TradingView first, fallbacks to yfinance on failure.
    """
    # FALLBACK 1: TRADINGVIEW (tvDatafeed)
    tv_ticker = ticker.replace('.NS', '')
    logger.info(f"Fetching data from TradingView for {tv_ticker}...")
    try:
        # 60 days * ~25 bars/day for 15m = 1500 bars. We'll pull 2000 to be safe.
        n_bars = 2000 if interval in ["15m", "5m", "1m"] else 500
        df_tv = _fetch_tv_series(tv_ticker, "NSE", interval, n_bars)
        if not df_tv.empty:
            return _add_market_context(df_tv, period, interval)
        else:
            logger.warning(f"TradingView returned empty for {tv_ticker}, falling back to yfinance.")
    except Exception as e:
        logger.error(f"TradingView fetch failed for {tv_ticker}: {e}. Falling back to yfinance.")

    # FALLBACK 2: YFINANCE
    yf_ticker = f"{ticker}.NS" if "." not in ticker else ticker
    logger.info(f"Fetching data from yfinance for {yf_ticker}...")
    import time
    time.sleep(1.2) # Prevent yfinance rate limit (429 Too Many Requests)
    try:
        df_yf = yf.Ticker(yf_ticker).history(period=period, interval=interval)
        if df_yf.empty:
            return pd.DataFrame()
            
        df_yf = df_yf.reset_index()
        if 'Datetime' not in df_yf.columns and 'Date' in df_yf.columns:
            df_yf.rename(columns={'Date': 'Datetime'}, inplace=True)
            
        df_yf['Datetime'] = pd.to_datetime(df_yf['Datetime'], utc=True)
        df_yf.set_index('Datetime', inplace=True)
        
        cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        df_yf = df_yf[cols]
        
        return _add_market_context(df_yf, period, interval)
    except Exception as e:
        logger.error(f"yfinance fetch failed: {e}")
        return pd.DataFrame()

_MARKET_CONTEXT_CACHE = {}

def _add_market_context(df_new: pd.DataFrame, period: str, interval: str) -> pd.DataFrame:
    """Helper to add VIX and Index context to a DataFrame, with resilient caching."""
    is_indian = True 
    vix_ticker = "^INDIAVIX" if is_indian else "^VIX"
    index_ticker = "^NSEI" if is_indian else "SPY"
    
    cache_key = f"{period}_{interval}"
    now = datetime.now()
    
    vix = pd.DataFrame()
    spy = pd.DataFrame()
    
    try:
        # Use cache if less than 15 minutes old to avoid rate limits
        if cache_key in _MARKET_CONTEXT_CACHE and (now - _MARKET_CONTEXT_CACHE[cache_key]['time']).total_seconds() < 900:
            vix = _MARKET_CONTEXT_CACHE[cache_key]['vix']
            spy = _MARKET_CONTEXT_CACHE[cache_key]['spy']
        else:
            prev_cached = _MARKET_CONTEXT_CACHE.get(cache_key, {})
            # 1. Try TradingView first for NIFTY and INDIAVIX
            try:
                spy = _fetch_tv_series("NIFTY", "NSE", interval, 500)
                vix = _fetch_tv_series("INDIAVIX", "NSE", interval, 500)
            except Exception as tv_err:
                logger.warning(f"TradingView market context error ({tv_err}).")

            # 2. Fallback to yfinance only for any series still empty
            if vix.empty or spy.empty:
                try:
                    if vix.empty:
                        vix = yf.Ticker(vix_ticker).history(period=period, interval=interval)
                    if spy.empty:
                        spy = yf.Ticker(index_ticker).history(period=period, interval=interval)
                except Exception as yf_err:
                    logger.warning(f"Yahoo Finance fallback error for market context ({yf_err}). Using cached data.")

            if vix.empty and 'vix' in prev_cached:
                vix = prev_cached['vix']
            if spy.empty and 'spy' in prev_cached:
                spy = prev_cached['spy']

            # Always record cache timestamp so failures don't retry 39 times in the same scan loop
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
            if 'VIX_Close' not in df_new.columns:
                df_new['VIX_Close'] = 0.0
            
        if not spy.empty:
            if spy.index.tz is None: spy.index = spy.index.tz_localize('UTC')
            else: spy.index = spy.index.tz_convert('UTC')
            spy_data = spy[['Close']].rename(columns={'Close': 'SPY_Close'})
            spy_data['SPY_Return'] = spy_data['SPY_Close'].pct_change()
            spy_data.index = pd.to_datetime(spy_data.index, utc=True).astype('datetime64[s, UTC]')
            
            df_new = pd.merge_asof(df_new.sort_index(), spy_data.sort_index(), left_index=True, right_index=True, direction='backward', tolerance=pd.Timedelta('4h'))
        else:
            if 'SPY_Close' not in df_new.columns:
                df_new['SPY_Close'] = 0.0
            if 'SPY_Return' not in df_new.columns:
                df_new['SPY_Return'] = 0.0
            
        df_new['VIX_Close'] = df_new['VIX_Close'].ffill().bfill().fillna(0.0)
        df_new['SPY_Close'] = df_new['SPY_Close'].ffill().bfill().fillna(0.0)
        df_new['SPY_Return'] = df_new['SPY_Return'].fillna(0.0)
    except Exception as e:
        logger.error(f"Error merging context data: {e}")
        if 'VIX_Close' not in df_new.columns: df_new['VIX_Close'] = 0.0
        if 'SPY_Close' not in df_new.columns: df_new['SPY_Close'] = 0.0
        if 'SPY_Return' not in df_new.columns: df_new['SPY_Return'] = 0.0
        
    return df_new.reset_index()

if __name__ == "__main__":
    df = fetch_stock_data("RELIANCE.NS", period="5d", interval="1h")
    print(df.head())
    print("Total Rows:", len(df))
