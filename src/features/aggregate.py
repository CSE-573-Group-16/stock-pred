"""Aggregate news features to bar level with time decay."""

import pandas as pd
import numpy as np
from typing import Optional
from src.utils.time import parse_duration


def roll_news_to_bars(df_news: pd.DataFrame, df_bars: pd.DataFrame, 
                     lookback: str = "4h", decay_half_life: str = "1h") -> pd.DataFrame:
    """
    Aggregate news features to bar level with time decay.
    
    For each bar time, gather news in (bar_time - lookback, bar_time].
    Apply exponential decay weights: w = 0.5 ** (delta / half_life).
    
    Args:
        df_news: News dataframe with columns: datetime_gmt, ticker, and lexicon features (lex_*)
        df_bars: Bars dataframe with columns: datetime_gmt, ticker, horizon
        lookback: Lookback window (e.g., "4h")
        decay_half_life: Half-life for decay (e.g., "1h")
        
    Returns:
        DataFrame with news-derived features per bar (prefixed with "news_")
    """
    lookback_td = parse_duration(lookback)
    half_life_td = parse_duration(decay_half_life)
    
    # Get lexicon feature columns
    lex_cols = [col for col in df_news.columns if col.startswith("lex_")]
    
    if len(lex_cols) == 0:
        # No lexicon features, create empty list
        lex_cols = []
    
    # Prepare output
    result_rows = []
    
    # Group bars by ticker and horizon
    for (ticker, horizon), bar_group in df_bars.groupby(["ticker", "horizon"]):
        bar_group = bar_group.sort_values("datetime_gmt").reset_index(drop=True)
        
        # Get news for this ticker
        news_group = df_news[df_news["ticker"] == ticker].copy()
        news_group = news_group.sort_values("datetime_gmt").reset_index(drop=True)
        
        if len(news_group) == 0:
            # No news, fill with zeros
            for _, bar_row in bar_group.iterrows():
                row = {
                    "datetime_gmt": bar_row["datetime_gmt"],
                    "ticker": ticker,
                    "horizon": horizon
                }
                row["news_count"] = 0
                row["news_has_any"] = 0
                row["news_time_since_last"] = np.nan
                row["news_source_diversity"] = 0
                if len(lex_cols) > 0:
                    for col in lex_cols:
                        row[f"news_{col.replace('lex_', '')}"] = 0.0
                result_rows.append(row)
            continue
        
        # For each bar, aggregate news in lookback window
        for _, bar_row in bar_group.iterrows():
            bar_time = bar_row["datetime_gmt"]
            window_start = bar_time - lookback_td
            
            # Find news in window
            mask = (news_group["datetime_gmt"] > window_start) & (news_group["datetime_gmt"] <= bar_time)
            window_news = news_group[mask].copy()
            
            if len(window_news) == 0:
                # No news in window
                row = {
                    "datetime_gmt": bar_time,
                    "ticker": ticker,
                    "horizon": horizon,
                    "news_count": 0,
                    "news_has_any": 0,
                    "news_time_since_last": np.nan,
                    "news_source_diversity": 0
                }
                if len(lex_cols) > 0:
                    for col in lex_cols:
                        row[f"news_{col.replace('lex_', '')}"] = 0.0
                result_rows.append(row)
            else:
                # Compute time deltas and decay weights
                time_deltas = (bar_time - window_news["datetime_gmt"]).dt.total_seconds() / 3600  # hours
                decay_weights = 0.5 ** (time_deltas / (half_life_td.total_seconds() / 3600))
                
                # Aggregate lexicon features (weighted mean)
                row = {
                    "datetime_gmt": bar_time,
                    "ticker": ticker,
                    "horizon": horizon,
                    "news_count": len(window_news),
                    "news_has_any": 1,
                    "news_time_since_last": min(time_deltas) * 60,  # minutes, capped later
                    "news_source_diversity": window_news["source"].nunique() if "source" in window_news.columns else 0
                }
                
                # Weighted mean of lexicon features
                if len(lex_cols) > 0:
                    for col in lex_cols:
                        values = window_news[col].values
                        weights = decay_weights.values
                        # Handle NaN values
                        valid_mask = ~np.isnan(values)
                        if valid_mask.any():
                            weighted_mean = np.average(values[valid_mask], weights=weights[valid_mask])
                        else:
                            weighted_mean = 0.0
                        row[f"news_{col.replace('lex_', '')}"] = weighted_mean
                
                result_rows.append(row)
    
    result_df = pd.DataFrame(result_rows)
    
    # Cap time_since_last at reasonable value (e.g., 1000 minutes)
    if "news_time_since_last" in result_df.columns:
        result_df["news_time_since_last"] = result_df["news_time_since_last"].fillna(1000).clip(upper=1000)
    
    return result_df

