"""Technical indicators using pandas (pure implementation to avoid numpy 2.x dependency issues)."""

import pandas as pd
import numpy as np
from typing import Optional

# Try to import pandas_ta, but fall back to pure pandas if not available
try:
    import pandas_ta as ta
    HAS_PANDAS_TA = True
except ImportError:
    HAS_PANDAS_TA = False


def add_technical_features(df_bars: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators to bars dataframe.
    
    Adds:
        - SMA 3, 10, 20
        - EMA 10, 20
        - RSI 14
        - MACD (12, 26, 9)
        - Bollinger Bands (20, 2)
        - Rolling returns (1, 3, 5 bars)
        - Rolling volatility (20)
        - OBV
    
    All columns prefixed with "tech_".
    
    Args:
        df_bars: DataFrame with columns: datetime_gmt, close, high, low, volume
        
    Returns:
        DataFrame with technical features added
    """
    df = df_bars.copy()
    
    # Ensure sorted by time
    df = df.sort_values("datetime_gmt").reset_index(drop=True)
    
    # SMA (Simple Moving Average)
    df["tech_sma_3"] = df["close"].rolling(window=3).mean()
    df["tech_sma_10"] = df["close"].rolling(window=10).mean()
    df["tech_sma_20"] = df["close"].rolling(window=20).mean()
    
    # EMA (Exponential Moving Average)
    df["tech_ema_10"] = df["close"].ewm(span=10, adjust=False).mean()
    df["tech_ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    
    # RSI (Relative Strength Index)
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["tech_rsi_14"] = 100 - (100 / (1 + rs))
    
    # MACD (Moving Average Convergence Divergence)
    ema_12 = df["close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["close"].ewm(span=26, adjust=False).mean()
    df["tech_macd"] = ema_12 - ema_26
    df["tech_macd_signal"] = df["tech_macd"].ewm(span=9, adjust=False).mean()
    df["tech_macd_hist"] = df["tech_macd"] - df["tech_macd_signal"]
    
    # Bollinger Bands
    bb_period = 20
    bb_std = 2
    df["tech_bb_middle"] = df["close"].rolling(window=bb_period).mean()
    bb_std_val = df["close"].rolling(window=bb_period).std()
    df["tech_bb_upper"] = df["tech_bb_middle"] + (bb_std * bb_std_val)
    df["tech_bb_lower"] = df["tech_bb_middle"] - (bb_std * bb_std_val)
    df["tech_bb_width"] = (df["tech_bb_upper"] - df["tech_bb_lower"]) / df["tech_bb_middle"]
    
    # Rolling returns
    df["tech_return_1"] = df["close"].pct_change(1)
    df["tech_return_3"] = df["close"].pct_change(3)
    df["tech_return_5"] = df["close"].pct_change(5)
    
    # Rolling volatility (20-period)
    df["tech_volatility_20"] = df["close"].pct_change().rolling(window=20).std()
    
    # OBV (On-Balance Volume)
    obv = np.where(df["close"].diff() > 0, df["volume"],
                   np.where(df["close"].diff() < 0, -df["volume"], 0))
    df["tech_obv"] = pd.Series(obv, index=df.index).cumsum()
    
    return df

