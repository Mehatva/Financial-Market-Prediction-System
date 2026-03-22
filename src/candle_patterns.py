import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

def add_candle_pattern_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects 8 classic candlestick patterns and adds them as binary feature columns.

    Patterns detected:
        - Doji: open ≈ close (indecision)
        - Hammer: small body, long lower wick (bullish reversal)
        - Shooting Star: small body, long upper wick (bearish reversal)
        - Bullish Engulfing: current bullish candle wraps prior bearish candle
        - Bearish Engulfing: current bearish candle wraps prior bullish candle
        - Morning Star: 3-bar bullish reversal
        - Evening Star: 3-bar bearish reversal
        - Spinning Top: small real body, long wicks on both sides (indecision)

    Returns:
        pd.DataFrame with additional binary columns for each pattern.
    """
    logger.info("Detecting candlestick patterns...")
    data = df.copy()

    o = data['Open']
    h = data['High']
    l = data['Low']
    c = data['Close']

    body = (c - o).abs()
    candle_range = h - l
    upper_wick = h - c.where(c > o, o)   # distance from top of body to High
    lower_wick = c.where(c < o, o) - l   # distance from bottom of body to Low

    # --- 1. Doji ---
    # Body is <= 5% of total candle range
    doji_threshold = 0.05
    data['Pat_Doji'] = (body <= doji_threshold * candle_range.replace(0, np.nan)).fillna(False).astype(int)

    # --- 2. Hammer ---
    # Small body (top 30% of range), long lower wick (>= 60% of range), tiny upper wick
    data['Pat_Hammer'] = (
        (body <= 0.3 * candle_range) &
        (lower_wick >= 0.6 * candle_range) &
        (upper_wick <= 0.1 * candle_range)
    ).astype(int)

    # --- 3. Shooting Star ---
    # Small body (bottom 30% of range), long upper wick (>= 60%), tiny lower wick
    data['Pat_ShootingStar'] = (
        (body <= 0.3 * candle_range) &
        (upper_wick >= 0.6 * candle_range) &
        (lower_wick <= 0.1 * candle_range)
    ).astype(int)

    # --- 4. Bullish Engulfing ---
    # Today is bullish (c > o), yesterday was bearish (prev_c < prev_o),
    # and today's body completely wraps yesterday's body
    prev_o = o.shift(1)
    prev_c = c.shift(1)
    data['Pat_BullishEngulfing'] = (
        (c > o) &          # today bullish
        (prev_c < prev_o) &  # yesterday bearish
        (o <= prev_c) &    # today opened below yesterday close
        (c >= prev_o)      # today closed above yesterday open
    ).astype(int)

    # --- 5. Bearish Engulfing ---
    data['Pat_BearishEngulfing'] = (
        (c < o) &          # today bearish
        (prev_c > prev_o) &  # yesterday bullish
        (o >= prev_c) &    # today opened above yesterday close
        (c <= prev_o)      # today closed below yesterday open
    ).astype(int)

    # --- 6. Morning Star (3-bar bullish reversal) ---
    # Bar -2: large bearish candle
    # Bar -1: small body (star), gap down
    # Bar  0: large bullish candle closing past midpoint of bar -2
    prev2_o = o.shift(2)
    prev2_c = c.shift(2)
    prev1_o = o.shift(1)
    prev1_c = c.shift(1)
    prev2_body = (prev2_c - prev2_o).abs()
    prev1_body = (prev1_c - prev1_o).abs()

    data['Pat_MorningStar'] = (
        (prev2_c < prev2_o) &                     # bar-2: bearish
        (prev1_body <= 0.3 * prev2_body) &         # bar-1: small star
        (c > o) &                                   # bar-0: bullish
        (c > prev2_o - 0.5 * prev2_body)            # bar-0 closes above midpoint of bar-2
    ).astype(int)

    # --- 7. Evening Star (3-bar bearish reversal) ---
    data['Pat_EveningStar'] = (
        (prev2_c > prev2_o) &                      # bar-2: bullish
        (prev1_body <= 0.3 * prev2_body) &          # bar-1: small star
        (c < o) &                                    # bar-0: bearish
        (c < prev2_o + 0.5 * prev2_body)             # bar-0 closes below midpoint of bar-2
    ).astype(int)

    # --- 8. Spinning Top ---
    # Small real body (< 30% of range), significant wicks on both sides (> 20% each)
    data['Pat_SpinningTop'] = (
        (body <= 0.3 * candle_range) &
        (upper_wick >= 0.2 * candle_range) &
        (lower_wick >= 0.2 * candle_range)
    ).astype(int)

    pattern_cols = [col for col in data.columns if col.startswith('Pat_')]
    total_patterns = data[pattern_cols].sum().sum()
    logger.info(f"Candlestick pattern detection complete. Total pattern occurrences: {total_patterns}")
    logger.info(f"Pattern distribution:\n{data[pattern_cols].sum().to_string()}")

    return data
