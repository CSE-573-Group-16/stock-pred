# Common utility functions.

import pandas as pd
import numpy as np
from typing import List, Tuple


def time_split(df: pd.DataFrame, train_pct: float = 0.6, val_pct: float = 0.2, 
               test_pct: float = 0.2, time_col: str = "datetime_gmt") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    assert abs(train_pct + val_pct + test_pct - 1.0) < 1e-6, "Percentages must sum to 1.0"
    
    df = df.sort_values(time_col).reset_index(drop=True)
    n = len(df)
    
    train_end = int(n * train_pct)
    val_end = train_end + int(n * val_pct)
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    return train_df, val_df, test_df


def ensure_monotonic(df: pd.DataFrame, time_col: str = "datetime_gmt") -> pd.DataFrame:
    
    df = df.sort_values(time_col).reset_index(drop=True)
    
    # Remove duplicates, keeping first
    before = len(df)
    df = df.drop_duplicates(subset=[time_col], keep="first").reset_index(drop=True)
    after = len(df)
    
    if before != after:
        print(f"Removed {before - after} duplicate timestamps")
    
    # Assert monotonic
    assert df[time_col].is_monotonic_increasing, "Timestamps must be strictly increasing"
    
    return df

