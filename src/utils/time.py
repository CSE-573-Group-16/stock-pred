# Time utility functions for timezone handling and conversions.

import pandas as pd
from typing import Union


def parse_time_string(time_str: str) -> pd.Timestamp:
    
    dt = pd.to_datetime(time_str, utc=True)
    if dt.tz is None:
        dt = dt.tz_localize("UTC")
    return dt


def parse_chart_datetime(date_str: str, time_str: str) -> pd.Timestamp:
    
    dt_str = f"{date_str} {time_str}"
    dt = pd.to_datetime(dt_str, format="%Y.%m.%d %H:%M", utc=True)
    if dt.tz is None:
        dt = dt.tz_localize("UTC")
    return dt


def parse_duration(duration_str: str) -> pd.Timedelta:
    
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

