"""Time utility functions for timezone handling and conversions."""

import pandas as pd
from typing import Union


def parse_time_string(time_str: str) -> pd.Timestamp:
    """
    Parse a time string and convert to UTC timezone-aware Timestamp.
    
    Args:
        time_str: Time string in various formats (ISO with timezone, etc.)
        
    Returns:
        Timezone-aware UTC Timestamp
    """
    dt = pd.to_datetime(time_str, utc=True)
    if dt.tz is None:
        dt = dt.tz_localize("UTC")
    return dt


def parse_chart_datetime(date_str: str, time_str: str) -> pd.Timestamp:
    """
    Parse chart date and time strings and create UTC timezone-aware Timestamp.
    
    Args:
        date_str: Date string like "2017.11.09"
        time_str: Time string like "18:50"
        
    Returns:
        Timezone-aware UTC Timestamp
    """
    dt_str = f"{date_str} {time_str}"
    dt = pd.to_datetime(dt_str, format="%Y.%m.%d %H:%M", utc=True)
    if dt.tz is None:
        dt = dt.tz_localize("UTC")
    return dt


def parse_duration(duration_str: str) -> pd.Timedelta:
    """
    Parse duration string like "4h", "1h", "15m" to Timedelta.
    
    Args:
        duration_str: Duration string (e.g., "4h", "1h", "15m", "1d")
        
    Returns:
        Timedelta object
    """
    if duration_str.endswith("h"):
        hours = float(duration_str[:-1])
        return pd.Timedelta(hours=hours)
    elif duration_str.endswith("m"):
        minutes = float(duration_str[:-1])
        return pd.Timedelta(minutes=minutes)
    elif duration_str.endswith("d"):
        days = float(duration_str[:-1])
        return pd.Timedelta(days=days)
    else:
        raise ValueError(f"Unknown duration format: {duration_str}")

