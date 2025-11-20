"""Data loaders for charts (CSV) and news (JSON)."""

import pandas as pd
import json
import os
import hashlib
from pathlib import Path
from typing import List, Optional
import uuid

from src.utils.time import parse_chart_datetime, parse_time_string
from src.utils.common import ensure_monotonic


# Ticker inference keywords
AAPL_KEYWORDS = ["AAPL", "Apple", "iPhone", "Mac", "Cupertino", "Tim Cook", "Apple Inc."]
AMZN_KEYWORDS = ["AMZN", "Amazon", "Bezos", "Prime", "AWS", "Amazon.com"]


def _infer_ticker(title: str, text: str) -> List[str]:
    """
    Infer ticker(s) from title and text using keyword matching.
    
    Args:
        title: Article title
        text: Article body text
        
    Returns:
        List of ticker symbols (can be empty, ["AAPL"], ["AMZN"], or ["AAPL", "AMZN"])
    """
    combined = f"{title} {text}".lower()
    tickers = []
    
    if any(kw.lower() in combined for kw in AAPL_KEYWORDS):
        tickers.append("AAPL")
    
    if any(kw.lower() in combined for kw in AMZN_KEYWORDS):
        tickers.append("AMZN")
    
    return tickers


def _parse_news_file(filepath: Path) -> List[dict]:
    """
    Parse a single news JSON file (can be object or array).
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        List of article dictionaries
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        return [data]
    else:
        return []


def load_all_charts(charts_dir: str = "./CHARTS") -> pd.DataFrame:
    """
    Load all chart CSV files and combine into a single dataframe.
    
    Schema:
        datetime_gmt (tz-aware UTC)
        ticker (string: "AMZN"|"AAPL")
        horizon (string: "5m"|"15m"|"30m"|"1h"|"4h"|"1d")
        open, high, low, close, volume
    
    Args:
        charts_dir: Directory containing CSV files
        
    Returns:
        Combined dataframe with all bars
    """
    charts_dir = Path(charts_dir)
    all_bars = []
    
    # Map filename patterns to ticker and horizon
    horizon_map = {
        5: "5m",
        15: "15m",
        30: "30m",
        60: "1h",
        240: "4h",
        1440: "1d"
    }
    
    for csv_file in charts_dir.glob("*.csv"):
        filename = csv_file.stem.upper()
        
        # Extract ticker
        if filename.startswith("AMAZON"):
            ticker = "AMZN"
            base = "AMAZON"
        elif filename.startswith("APPLE"):
            ticker = "AAPL"
            base = "APPLE"
        else:
            print(f"Warning: Unknown ticker in {csv_file.name}, skipping")
            continue
        
        # Extract horizon
        horizon_num = None
        for num in horizon_map.keys():
            if base + str(num) in filename:
                horizon_num = num
                break
        
        if horizon_num is None:
            print(f"Warning: Unknown horizon in {csv_file.name}, skipping")
            continue
        
        horizon = horizon_map[horizon_num]
        
        # Read CSV (no header)
        try:
            df = pd.read_csv(csv_file, header=None, names=["Date", "Time", "Open", "High", "Low", "Close", "Volume"])
        except Exception as e:
            print(f"Error reading {csv_file.name}: {e}, skipping")
            continue
        
        # Build datetime_gmt
        df["datetime_gmt"] = df.apply(
            lambda row: parse_chart_datetime(str(row["Date"]), str(row["Time"])),
            axis=1
        )
        
        # Add ticker and horizon
        df["ticker"] = ticker
        df["horizon"] = horizon
        
        # Select and reorder columns
        df = df[["datetime_gmt", "ticker", "horizon", "Open", "High", "Low", "Close", "Volume"]]
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        
        all_bars.append(df)
    
    if not all_bars:
        raise ValueError("No valid chart files found")
    
    # Combine and sort
    combined = pd.concat(all_bars, ignore_index=True)
    combined = ensure_monotonic(combined, time_col="datetime_gmt")
    
    # Assert schema
    required_cols = ["datetime_gmt", "ticker", "horizon", "open", "high", "low", "close", "volume"]
    assert all(col in combined.columns for col in required_cols), f"Missing columns: {set(required_cols) - set(combined.columns)}"
    assert combined["datetime_gmt"].dt.tz is not None, "datetime_gmt must be timezone-aware"
    assert combined["ticker"].isin(["AMZN", "AAPL"]).all(), "Ticker must be AMZN or AAPL"
    assert combined["horizon"].isin(["5m", "15m", "30m", "1h", "4h", "1d"]).all(), "Invalid horizon"
    
    print(f"Loaded {len(combined)} bars from {len(all_bars)} files")
    return combined


def load_all_news(news_dir: str = "./NEWS") -> pd.DataFrame:
    """
    Load all news JSON files and combine into a single dataframe.
    
    Schema:
        news_id (string)
        datetime_gmt (tz-aware UTC)
        ticker (string: "AAPL"|"AMZN")
        title, body, source, url
    
    Args:
        news_dir: Directory containing JSON files
        
    Returns:
        Combined dataframe with all news articles
    """
    news_dir = Path(news_dir)
    all_articles = []
    
    for json_file in sorted(news_dir.glob("news_*.json")):
        articles = _parse_news_file(json_file)
        
        for idx, article in enumerate(articles):
            try:
                # Parse published time
                published_str = article.get("published") or article.get("thread", {}).get("published")
                if not published_str:
                    continue
                
                datetime_gmt = parse_time_string(published_str)
                
                # Extract fields
                title = article.get("title", "")
                text = article.get("text", "") or article.get("body", "") or article.get("content", "")
                url = article.get("url", "")
                source = article.get("thread", {}).get("site_full", "") or article.get("thread", {}).get("site", "")
                
                # Infer ticker
                tickers = _infer_ticker(title, text)
                
                # Create one row per ticker
                for ticker in tickers:
                    # Generate news_id
                    content_hash = hashlib.md5(f"{json_file.name}_{idx}_{title}_{url}".encode()).hexdigest()[:8]
                    news_id = f"{json_file.stem}_{idx}_{content_hash}"
                    
                    all_articles.append({
                        "news_id": news_id,
                        "datetime_gmt": datetime_gmt,
                        "ticker": ticker,
                        "title": title,
                        "body": text,
                        "source": source,
                        "url": url
                    })
            except Exception as e:
                print(f"Error processing article in {json_file.name}: {e}, skipping")
                continue
    
    if not all_articles:
        print("Warning: No valid news articles found")
        return pd.DataFrame(columns=["news_id", "datetime_gmt", "ticker", "title", "body", "source", "url"])
    
    df = pd.DataFrame(all_articles)
    
    # Drop rows without ticker (shouldn't happen, but safety check)
    df = df[df["ticker"].isin(["AAPL", "AMZN"])].copy()
    
    # Deduplicate by (datetime_gmt, title, source), keep first
    before = len(df)
    df = df.drop_duplicates(subset=["datetime_gmt", "title", "source"], keep="first").reset_index(drop=True)
    after = len(df)
    
    if before != after:
        print(f"Deduplicated: removed {before - after} duplicate articles")
    
    # Sort by time
    df = df.sort_values("datetime_gmt").reset_index(drop=True)
    
    # Assert schema
    required_cols = ["news_id", "datetime_gmt", "ticker", "title", "body", "source", "url"]
    assert all(col in df.columns for col in required_cols), f"Missing columns: {set(required_cols) - set(df.columns)}"
    if len(df) > 0:
        assert df["datetime_gmt"].dt.tz is not None, "datetime_gmt must be timezone-aware"
        assert df["ticker"].isin(["AAPL", "AMZN"]).all(), "Ticker must be AAPL or AMZN"
    
    print(f"Loaded {len(df)} news articles")
    return df

