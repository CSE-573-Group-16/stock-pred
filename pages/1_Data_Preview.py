#Streamlit page 1: Data Preview.

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.io.loaders import load_all_charts, load_all_news

# Page config
st.set_page_config(
    page_title="Data Preview",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Preview")

# Sidebar with settings (consistent across all pages)
with st.sidebar:
    st.title("📈 Stock Prediction Pipeline")
    st.markdown("---")
    
    # Load config for defaults
    try:
        config_path = Path(__file__).parent.parent / "conf" / "config.yaml"
        with open(config_path, "r") as f:
            import yaml
            config = yaml.safe_load(f)
    except:
        config = {"ui": {"default_ticker": "AAPL", "default_horizon": "15m"}}
    
    st.subheader("Settings")
    current_ticker = st.session_state.get("ticker", config["ui"]["default_ticker"])
    ticker = st.selectbox("Ticker", ["AAPL", "AMZN"], 
                         index=0 if current_ticker == "AAPL" else 1)
    
    current_horizon = st.session_state.get("horizon", config["ui"]["default_horizon"])
    horizon_options = ["5m", "15m", "30m", "1h", "4h", "1d"]
    try:
        horizon_idx = horizon_options.index(current_horizon)
    except ValueError:
        horizon_idx = 1  # Default to 15m
    horizon = st.selectbox("Horizon", horizon_options, index=horizon_idx)
    
    st.session_state.ticker = ticker
    st.session_state.horizon = horizon

# Load data
@st.cache_data
def load_charts_data():
    try:
        return load_all_charts()
    except Exception as e:
        st.error(f"Error loading charts: {e}")
        return None

@st.cache_data
def load_news_data():
    try:
        return load_all_news()
    except Exception as e:
        st.error(f"Error loading news: {e}")
        return None

with st.spinner("Loading data..."):
    df_charts = load_charts_data()
    df_news = load_news_data()

if df_charts is None or df_news is None:
    st.stop()

# Get current settings (already set in sidebar)
ticker = st.session_state.get("ticker", "AAPL")
horizon = st.session_state.get("horizon", "15m")

# Filter by ticker
df_charts_filtered = df_charts[df_charts["ticker"] == ticker].copy()
df_news_filtered = df_news[df_news["ticker"] == ticker].copy()

# Overview
st.subheader("📈 Charts Data Overview")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Bars", len(df_charts_filtered))
col2.metric("Date Range", 
           f"{df_charts_filtered['datetime_gmt'].min().date()}" if len(df_charts_filtered) > 0 else "N/A",
           f"{df_charts_filtered['datetime_gmt'].max().date()}" if len(df_charts_filtered) > 0 else "N/A")
col3.metric("Tickers", df_charts["ticker"].nunique())
col4.metric("Horizons", df_charts["horizon"].nunique())

# Schema
st.subheader("📋 Charts Schema")
st.dataframe(df_charts_filtered.head(10), use_container_width=True)

st.subheader("📋 Charts Info")
st.write(f"**Columns**: {list(df_charts_filtered.columns)}")
st.write(f"**Missing values**:")
missing = df_charts_filtered.isnull().sum()
st.dataframe(missing[missing > 0] if missing.sum() > 0 else pd.DataFrame({"Column": [], "Missing": []}))

# Price chart
st.subheader("💰 Price Chart (Close)")
if len(df_charts_filtered) > 0:
    # Filter by horizon if needed
    df_plot = df_charts_filtered[df_charts_filtered["horizon"] == horizon].copy()
    if len(df_plot) > 0:
        fig = px.line(df_plot, x="datetime_gmt", y="close", 
                     title=f"{ticker} {horizon} Close Price",
                     labels={"datetime_gmt": "Date", "close": "Close Price ($)"})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(f"No data for {ticker} {horizon}")

# News overview
st.subheader("📰 News Data Overview")
col1, col2, col3 = st.columns(3)
col1.metric("Total Articles", len(df_news_filtered))
col2.metric("Date Range",
           f"{df_news_filtered['datetime_gmt'].min().date()}" if len(df_news_filtered) > 0 else "N/A",
           f"{df_news_filtered['datetime_gmt'].max().date()}" if len(df_news_filtered) > 0 else "N/A")
col3.metric("Unique Sources", df_news_filtered["source"].nunique() if "source" in df_news_filtered.columns else 0)

# News per day histogram
st.subheader("📊 News Articles per Day")
if len(df_news_filtered) > 0:
    df_news_filtered["date"] = df_news_filtered["datetime_gmt"].dt.date
    news_per_day = df_news_filtered.groupby("date").size().reset_index(name="count")
    fig = px.histogram(news_per_day, x="date", y="count", 
                      title="News Articles per Day",
                      labels={"date": "Date", "count": "Number of Articles"})
    st.plotly_chart(fig, use_container_width=True)

# News schema
st.subheader("📋 News Schema")
st.dataframe(df_news_filtered[["datetime_gmt", "ticker", "title", "source", "url"]].head(10), use_container_width=True)

# Sample news
st.subheader("📰 Sample News Articles")
if len(df_news_filtered) > 0:
    sample_size = st.slider("Number of articles to show", 1, min(20, len(df_news_filtered)), 5)
    sample_news = df_news_filtered.head(sample_size)
    
    for idx, row in sample_news.iterrows():
        with st.expander(f"**{row['title']}** - {row['datetime_gmt']}"):
            st.write(f"**Source**: {row.get('source', 'N/A')}")
            st.write(f"**URL**: {row.get('url', 'N/A')}")
            st.write(f"**Body** (first 500 chars): {row.get('body', '')[:500]}...")

