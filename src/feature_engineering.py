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

def compute_adx(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Computes Average Directional Index (ADX) over a specified rolling window.
    ADX < 20 indicates rangebound / choppy markets.
    """
    high = df['High']
    low = df['Low']
    close = df['Close']

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0/window, adjust=False).mean()
    plus_di = 100.0 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1.0/window, adjust=False).mean() / (atr + 1e-9))
    minus_di = 100.0 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1.0/window, adjust=False).mean() / (atr + 1e-9))

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    adx = dx.ewm(alpha=1.0/window, adjust=False).mean()
    return adx

def compute_choppiness_index(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Computes Choppiness Index (CHOP) over a specified rolling window.
    CHOP > 55 indicates high consolidation / sideways whipsaw zone.
    """
    high = df['High']
    low = df['Low']
    close = df['Close']

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr1_true = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    sum_atr = tr1_true.rolling(window=window).sum()
    max_high = high.rolling(window=window).max()
    min_low = low.rolling(window=window).min()

    range_hl = max_high - min_low + 1e-9
    ratio = sum_atr / range_hl
    ratio = np.maximum(ratio, 1e-9)
    chop = 100.0 * (np.log10(ratio) / np.log10(window))
    return chop


def add_features(df: pd.DataFrame, current_sentiment: float = 0.0,
                 move_threshold: float = 0.005, timeframe: str = "daily",
                 is_live: bool = False, market_data: dict = None) -> pd.DataFrame:
    """
    Adds advanced technical indicator features and the target variable to the DataFrame.

    Args:
        df: Raw OHLCV DataFrame from yfinance.
        current_sentiment: Optional float from news sentiment analysis.
        move_threshold: Minimum next-bar absolute return to keep a row (default 0.5%).
        timeframe: 'daily' (default) or 'hourly'. Controls rolling window sizes so that
                   indicators represent the same real-world duration regardless of bar size.
                   Hourly multiplier = 6.5 trading hours per day ≈ 7x daily windows.
        is_live: If True, does not drop the last `horizon` rows (needed for live prediction).
    """
    logger.info(f"Starting feature engineering for timeframe='{timeframe}'...")
    data = df.copy()

    # Daily:  SMA_20  = 20 days     | Hourly: ~140 hourly bars ≈ 3 calendar weeks
    # Daily:  SMA_50  = 50 days     | Hourly: ~350 hourly bars
    # We use a sensible scale factor: 1 trading day ≈ 7 hourly bars (6.5h rounded)
    # For 15m data in Indian markets: 6 hours 15 mins = 25 bars per day.
    if timeframe == "5m":
        W = 12
    elif timeframe == "15m":
        W = 25
    elif timeframe == "hourly":
        W = 7
    else:
        W = 1

    # 1. Moving Averages
    data['SMA_20'] = data['Close'].rolling(window=20 * W).mean()
    data['SMA_50'] = data['Close'].rolling(window=50 * W).mean()
    data['EMA_20'] = data['Close'].ewm(span=20 * W, adjust=False).mean()
    
    # 2. Volatility (Bollinger Bands & ATR)
    data['Volatility_20'] = data['Close'].rolling(window=20 * W).std()
    data['BB_Upper'] = data['SMA_20'] + (data['Volatility_20'] * 2)
    data['BB_Lower'] = data['SMA_20'] - (data['Volatility_20'] * 2)
    
    # Z-Score of Returns (Statistical Anomaly Detection)
    # Replaces simple RSI to identify true statistical over-extension
    data['Daily_Return'] = data['Close'].pct_change()
    data['Return_Z_Score'] = (data['Daily_Return'] - data['Daily_Return'].rolling(window=20 * W).mean()) / (data['Daily_Return'].rolling(window=20 * W).std() + 1e-9)

    # 2b. Cyclical Time Features
    time_col = 'Datetime' if 'Datetime' in data.columns else 'Date'
    if time_col in data.columns:
        dt = pd.to_datetime(data[time_col])
        data['Hour_Sin'] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
        data['Hour_Cos'] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
        data['Day_Sin'] = np.sin(2 * np.pi * dt.dt.dayofweek / 7.0)
        data['Day_Cos'] = np.cos(2 * np.pi * dt.dt.dayofweek / 7.0)
    else:
        # Fallback if no time column, though theoretically impossible from yfinance
        data['Hour_Sin'] = 0.0
        data['Hour_Cos'] = 0.0
        data['Day_Sin'] = 0.0
        data['Day_Cos'] = 0.0

    
    high_low = data['High'] - data['Low']
    high_close = np.abs(data['High'] - data['Close'].shift())
    low_close = np.abs(data['Low'] - data['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data['ATR_14'] = tr.rolling(window=14 * W).mean()
    data['ADX_14'] = compute_adx(data, window=14 * W)
    data['CHOP_14'] = compute_choppiness_index(data, window=14 * W)

    # 3. Institutional Alpha Features (Volume & Order Flow Proxy)
    # a. Intraday VWAP (Volume Weighted Average Price) - Resets daily
    typical_price = (data['High'] + data['Low'] + data['Close']) / 3
    data['Vol_Price'] = typical_price * data['Volume']
    if pd.api.types.is_datetime64_any_dtype(data.index):
        data['Cum_Vol_Price'] = data.groupby(data.index.date)['Vol_Price'].cumsum()
        data['Cum_Vol'] = data.groupby(data.index.date)['Volume'].cumsum()
    else:
        data['Cum_Vol_Price'] = data['Vol_Price'].cumsum()
        data['Cum_Vol'] = data['Volume'].cumsum()
        
    data['VWAP'] = data['Cum_Vol_Price'] / (data['Cum_Vol'] + 1e-9)
    data['VWAP_Distance'] = (data['Close'] - data['VWAP']) / (data['VWAP'] + 1e-9)
    # Z-Score of VWAP Distance to measure rubber-band extensions
    data['VWAP_Z_Score'] = (data['VWAP_Distance'] - data['VWAP_Distance'].rolling(20 * W).mean()) / (data['VWAP_Distance'].rolling(20 * W).std() + 1e-9)
    
    # b. Pseudo-OBV Momentum (On-Balance Volume Proxy)
    obv = np.where(data['Close'] > data['Close'].shift(1), data['Volume'], 
          np.where(data['Close'] < data['Close'].shift(1), -data['Volume'], 0))
    data['OBV'] = pd.Series(obv, index=data.index).cumsum()
    data['OBV_Slope_5'] = data['OBV'].diff(periods=5 * W) / (data['OBV'].shift(5 * W) + 1e-9)
    
    # c. Volume Imbalance Spike
    vol_mean_20 = data['Volume'].rolling(window=20 * W).mean()
    data['Volume_Spike_Ratio'] = data['Volume'] / (vol_mean_20 + 1e-9)
    
    # d. Sector Correlation & Relative Strength (if index data merged)
    if market_data and market_data.get("NIFTY") is not None and not market_data["NIFTY"].empty:
        nifty_df = market_data["NIFTY"]
        nifty_aligned = nifty_df['Close'].reindex(data.index, method='ffill')
        data['SPY_Close'] = nifty_aligned
        data['SPY_Return'] = nifty_aligned.pct_change()

    if 'SPY_Return' in data.columns:
        # 20-period rolling Beta to Index
        cov = data['Daily_Return'].rolling(window=20 * W).cov(data['SPY_Return'])
        var = data['SPY_Return'].rolling(window=20 * W).var()
        data['Sector_Beta'] = cov / (var + 1e-9)
        # Alpha/Relative Strength vs Index
        data['Relative_Strength_vs_Index'] = data['Daily_Return'] - data['SPY_Return']
        # Sector Momentum Lag (Arbitrage)
        data['Sector_Momentum_Lag_1'] = data['SPY_Return'].shift(1)
    else:
        data['Sector_Beta'] = 1.0
        data['Relative_Strength_vs_Index'] = 0.0
        data['Sector_Momentum_Lag_1'] = 0.0
        if 'SPY_Close' not in data.columns:
            data['SPY_Close'] = 0.0
        if 'SPY_Return' not in data.columns:
            data['SPY_Return'] = 0.0

    # e. India VIX Integration
    if market_data and market_data.get("VIX") is not None and not market_data["VIX"].empty:
        vix_df = market_data["VIX"]
        data['VIX_Close'] = vix_df['Close'].reindex(data.index, method='ffill')
        data['VIX_Spike'] = data['VIX_Close'] / (data['VIX_Close'].rolling(window=20 * W).mean() + 1e-9)
    elif 'VIX_Close' in data.columns:
        data['VIX_Spike'] = data['VIX_Close'] / (data['VIX_Close'].rolling(window=20 * W).mean() + 1e-9)
    else:
        data['VIX_Close'] = 15.0
        data['VIX_Spike'] = 1.0

    # 4. Filtered Momentum & Advanced Oscillators
    data['ROC_10'] = data['Close'].pct_change(periods=10 * W)
    data['RSI_14'] = compute_rsi(data['Close'], window=14 * W)
    
    # Stochastic RSI
    rsi_min = data['RSI_14'].rolling(window=14 * W).min()
    rsi_max = data['RSI_14'].rolling(window=14 * W).max()
    data['Stoch_RSI'] = (data['RSI_14'] - rsi_min) / (rsi_max - rsi_min + 1e-9)
    
    # MACD & MACD Histogram
    ema_12 = data['Close'].ewm(span=12 * W, adjust=False).mean()
    ema_26 = data['Close'].ewm(span=26 * W, adjust=False).mean()
    data['MACD'] = ema_12 - ema_26
    data['MACD_Signal'] = data['MACD'].ewm(span=9 * W, adjust=False).mean()
    data['MACD_Hist'] = data['MACD'] - data['MACD_Signal']

    # 5. Lag Features
    data['Lag_Return_1'] = data['Daily_Return'].shift(1)
    data['Lag_Return_2'] = data['Daily_Return'].shift(2)
    data['Lag_Return_3'] = data['Daily_Return'].shift(3)

    # 5. NLP Sentiment proxy
    simulated_historical_sentiment = data['Daily_Return'].rolling(5 * W).sum() * 5.0
    data['Sentiment_Proxy'] = simulated_historical_sentiment.fillna(0.0) + current_sentiment
    
    # 6. Candlestick Pattern Features (rule-based)
    data = add_candle_pattern_features(data)

    # 7. MARKET REGIME DETECTION (Volatility Percentile)
    # Calculate a rolling 10-day volatility percentile (reduced from 30 to fit yfinance limits)
    vol_window = 10 * W
    data['Vol_30'] = data['Daily_Return'].rolling(window=vol_window).std()
    
    # We use a rolling rank to get the percentile
    data['Vol_Percentile'] = data['Vol_30'].rolling(window=vol_window * 2).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5
    ).fillna(0.5) # Fallback to 50th percentile if data is short
    
    # Define Regime: 0: Low Vol, 1: Normal, 2: High Vol
    data['Market_Regime'] = 1 # Default Normal
    data.loc[data['Vol_Percentile'] < 0.25, 'Market_Regime'] = 0 # Low Vol
    data.loc[data['Vol_Percentile'] > 0.75, 'Market_Regime'] = 2 # High Vol

    # ── TRIPLE BARRIER TARGET VARIABLE (SWING MOMENTUM) ──────────────────────
    # Train the models to specifically detect multi-day momentum breakouts 
    # where price reaches +4.5% to +5.0% before hitting a -1.8% to -2.0% stop.
    if timeframe == "hourly":
        profit_target = 0.045  # 4.5% Swing Target
        stop_loss = 0.018      # 1.8% Swing Stop Loss (2.5:1 R:R)
        horizon = 35           # ~5 trading days (7 bars/day)
    elif timeframe == "daily":
        profit_target = 0.050  # 5.0% Swing Target
        stop_loss = 0.020      # 2.0% Swing Stop Loss
        horizon = 7            # 7 trading days
    elif timeframe == "5m":
        profit_target = 0.008  # 0.8% Micro-scalp Target
        stop_loss = 0.006      # 0.6% Micro-scalp Stop Loss
        horizon = 36           # ~3 hours (12 bars/hr)
    else:
        profit_target = 0.015  # 1.5%
        stop_loss = 0.010      # 1.0%
        horizon = 75           # 3 days (25 bars/day)
    
    # Store future high/low returns
    future_high_returns = pd.DataFrame({i: (data['High'].shift(-i) - data['Close']) / data['Close'] for i in range(1, horizon+1)})
    future_low_returns = pd.DataFrame({i: (data['Low'].shift(-i) - data['Close']) / data['Close'] for i in range(1, horizon+1)})
    
    hit_profit = future_high_returns >= profit_target
    hit_stop = future_low_returns <= -stop_loss
    
    # Determine the step (1 to horizon) where it first hits
    profit_hit_step = hit_profit.idxmax(axis=1)
    stop_hit_step = hit_stop.idxmax(axis=1)
    
    profit_any = hit_profit.any(axis=1)
    stop_any = hit_stop.any(axis=1)
    
    # If both hit, we compare the index to see which hit first.
    # If hit on the same day/hour, assume stop loss for conservatism.
    profit_first = profit_any & (~stop_any | (profit_hit_step < stop_hit_step))
    data['Target'] = profit_first.astype(int)
    
    # ── LIVE vs TRAINING DATA HANDLING ───────────────────────────────────────
    if is_live:
        # For live prediction, we need the latest rows even if their future outcome
        # (Target) is unknown. We fill Target with 0 to prevent dropna() from killing it.
        data['Target'] = data['Target'].fillna(0)
    else:
        # For training/backtesting, we must drop the last `horizon` rows because 
        # their outcome is unknown (Target would be bias-polluted or inaccurate).
        data = data.iloc[:-horizon].copy()

    # Drop NaN rows from rolling windows / lags
    initial_rows = len(data)
    data = data.dropna()
    logger.info(f"Dropped {initial_rows - len(data)} rows containing NaN features.")

    # ── MOVE THRESHOLD FILTER ─────────────────────────────────────────────────
    # With Triple Barrier, we don't necessarily need a strict move filter since the 
    # barrier handles flat markets natively (Target=0 if no target hit).
    # But we can keep it for edge cases or remove it entirely. Currently removed.

    logger.info("Advanced feature engineering complete.")
    return data

