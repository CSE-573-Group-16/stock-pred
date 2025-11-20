"""Label generation for direction prediction."""

import pandas as pd
import numpy as np
from typing import Optional


def make_direction_labels(df_bars: pd.DataFrame, horizon: str = "15m", forward: int = 1) -> pd.Series:
    """
    Create binary direction labels for each bar.
    
    For each row t, compute return to bar t+forward.
    Label: 1 if close[t+forward] >= close[t], else 0.
    
    Args:
        df_bars: DataFrame with columns: datetime_gmt, close, sorted by time
        horizon: Horizon string (for validation)
        forward: Number of bars forward to look
        
    Returns:
        Series of binary labels (last forward rows will be NaN)
    """
    df = df_bars.copy()
    df = df.sort_values("datetime_gmt").reset_index(drop=True)
    
    # Compute forward return
    future_close = df["close"].shift(-forward)
    returns = (future_close - df["close"]) / df["close"]
    
    # Binary label: 1 if return >= 0, else 0
    labels = (returns >= 0).astype(float)
    labels[returns.isna()] = np.nan
    
    return labels

