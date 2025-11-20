"""Trading calendar helpers for aligning news to bars."""

import pandas as pd
import numpy as np
from typing import Optional


def snap_to_next_bar(news_time_utc: pd.Timestamp, bar_times_index: pd.DatetimeIndex) -> pd.Timestamp:
    """
    Return the next bar time >= news_time.
    
    Args:
        news_time_utc: News publication time (UTC)
        bar_times_index: DatetimeIndex of bar times (sorted)
        
    Returns:
        Next bar time >= news_time, or NaT if beyond last bar
    """
    if len(bar_times_index) == 0:
        return pd.NaT
    
    # Find first bar time >= news_time
    mask = bar_times_index >= news_time_utc
    if mask.any():
        return bar_times_index[mask][0]
    else:
        return pd.NaT

