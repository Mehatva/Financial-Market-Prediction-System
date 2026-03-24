import pandas as pd
import numpy as np
import logging
try:
    from src.candle_patterns import add_candle_pattern_features
except ModuleNotFoundError:
    from candle_patterns import add_candle_pattern_features

logger = logging.getLogger(__name__)

def compute_rsi(data: pd.Series, window: int = 14) -> pd.Series:
    delta = data.diff()
    up = delta.where(delta > 0, 0.0)
    down = -delta.where(delta < 0, 0.0)
    roll_up = up.rolling(window=window).mean()
    roll_down = down.rolling(window=window).mean()
    rs = roll_up / roll_down
    return 100.0 - (100.0 / (1.0 + rs))

def add_features(df: pd.DataFrame, current_sentiment: float = 0.0,
                 move_threshold: float = 0.005, timeframe: str = "daily",
                 training: bool = True) -> pd.DataFrame:
    """
    Adds advanced technical indicator features and optionally the target variable to the DataFrame.

    Args:
        df: Raw OHLCV DataFrame.
        current_sentiment: Optional float from news sentiment analysis.
        move_threshold: Minimum next-bar absolute return (deprecated for Triple Barrier).
        timeframe: 'daily' (default) or 'hourly'.
        training: If True (default), calculates Triple Barrier target labels and drops trailing rows.
                 If False, skips label Generation and keeps all rows (used for live inference).
    """
    logger.info(f"Starting feature engineering (training={training}, timeframe='{timeframe}')...")
    data = df.copy()

    # ── Timeframe-aware window scaling ───────────────────────────────────────
    W = 7 if timeframe == "hourly" else 1    # window multiplier

    # 1. Moving Averages
    data['SMA_20'] = data['Close'].rolling(window=20 * W).mean()
    data['SMA_50'] = data['Close'].rolling(window=50 * W).mean()
    data['EMA_20'] = data['Close'].ewm(span=20 * W, adjust=False).mean()
    
    # 2. Volatility (Bollinger Bands & ATR)
    data['Volatility_20'] = data['Close'].rolling(window=20 * W).std()
    data['BB_Upper'] = data['SMA_20'] + (data['Volatility_20'] * 2)
    data['BB_Lower'] = data['SMA_20'] - (data['Volatility_20'] * 2)

    # 2b. Cyclical Time Features (Market Hours Focused)
    time_col = 'Datetime' if 'Datetime' in data.columns else 'Date'
    if time_col in data.columns:
        dt = pd.to_datetime(data[time_col])
        # General 24h Cyclical
        data['Hour_Sin'] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
        data['Hour_Cos'] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
        data['Day_Sin'] = np.sin(2 * np.pi * dt.dt.dayofweek / 7.0)
        data['Day_Cos'] = np.cos(2 * np.pi * dt.dt.dayofweek / 7.0)
        
        # Indian Market Specific (9:15 AM - 3:30 PM IST)
        # Convert to IST for logic (approximate using UTC offset)
        ist_dt = dt.dt.tz_convert('Asia/Kolkata') if dt.dt.tz is not None else dt
        market_open = ist_dt.dt.hour * 60 + ist_dt.dt.minute - (9 * 60 + 15)
        # Normalize to 0-1 range (375 min total market time)
        data['Market_Mins_Pct'] = (market_open / 375.0).clip(0, 1)
        # Proximity to 3:30 PM close (inverse)
        data['Close_Proximity'] = (375 - market_open).clip(0, 375) / 375.0
        # High-volatility end-of-day flag (3:00 PM - 3:30 PM)
        data['Is_EOD_Vol'] = ((ist_dt.dt.hour == 15) & (ist_dt.dt.minute >= 0)).astype(int)
    else:
        data['Hour_Sin'] = 0.0
        data['Hour_Cos'] = 0.0
        data['Day_Sin'] = 0.0
        data['Day_Cos'] = 0.0
        data['Market_Mins_Pct'] = 0.5
        data['Close_Proximity'] = 0.5
        data['Is_EOD_Vol'] = 0

    high_low = data['High'] - data['Low']
    high_close = np.abs(data['High'] - data['Close'].shift())
    low_close = np.abs(data['Low'] - data['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data['ATR_14'] = tr.rolling(window=14 * W).mean()

    # 3. Momentum (RSI, MACD, ROC)
    data['ROC_10'] = data['Close'].pct_change(periods=10 * W)
    data['RSI_14'] = compute_rsi(data['Close'], window=14 * W)

    ema_12 = data['Close'].ewm(span=12 * W, adjust=False).mean()
    ema_26 = data['Close'].ewm(span=26 * W, adjust=False).mean()
    data['MACD'] = ema_12 - ema_26
    data['MACD_Signal'] = data['MACD'].ewm(span=9 * W, adjust=False).mean()

    # 4. Returns & Lag Features
    data['Daily_Return'] = data['Close'].pct_change()
    data['Lag_Return_1'] = data['Daily_Return'].shift(1)
    data['Lag_Return_2'] = data['Daily_Return'].shift(2)
    data['Lag_Return_3'] = data['Daily_Return'].shift(3)

    # 5. NLP Sentiment proxy
    simulated_historical_sentiment = data['Daily_Return'].rolling(5 * W).sum() * 5.0
    data['Sentiment_Proxy'] = simulated_historical_sentiment.fillna(0.0) + current_sentiment
    
    # 6. Candlestick Pattern Features (rule-based)
    data = add_candle_pattern_features(data)

    if training:
        # ── TRIPLE BARRIER TARGET VARIABLE ───────────────────────────────────────
        profit_target = 0.015  # 1.5%
        stop_loss = 0.010      # 1.0%
        horizon = 24 if timeframe == "hourly" else 5
        
        future_high_returns = pd.DataFrame({i: (data['High'].shift(-i) - data['Close']) / data['Close'] for i in range(1, horizon+1)})
        future_low_returns = pd.DataFrame({i: (data['Low'].shift(-i) - data['Close']) / data['Close'] for i in range(1, horizon+1)})
        
        hit_profit = future_high_returns >= profit_target
        hit_stop = future_low_returns <= -stop_loss
        
        profit_hit_step = hit_profit.idxmax(axis=1)
        stop_hit_step = hit_stop.idxmax(axis=1)
        
        profit_any = hit_profit.any(axis=1)
        stop_any = hit_stop.any(axis=1)
        
        profit_first = profit_any & (~stop_any | (profit_hit_step < stop_hit_step))
        data['Target'] = profit_first.astype(int)
        
        # We must drop the last `horizon` rows because their outcome is fully unknown
        data = data.iloc[:-horizon].copy()

    # Drop NaN rows from rolling windows / lags
    initial_rows = len(data)
    data = data.dropna()
    logger.info(f"Dropped {initial_rows - len(data)} rows containing NaN features.")

    return data

