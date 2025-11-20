#Streamlit page 2: Feature Builder.

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.io.loaders import load_all_charts, load_all_news
from src.features.technical import add_technical_features
from src.features.text_lexicon import add_lexicon_features
from src.features.aggregate import roll_news_to_bars
from src.labeling.labels import make_direction_labels
from src.utils.common import time_split
import yaml

# Page config
st.set_page_config(
    page_title="Feature Builder",
    page_icon="🔧",
    layout="wide"
)

st.title("🔧 Feature Builder")

# Sidebar with settings
with st.sidebar:
    st.title("📈 Stock Prediction Pipeline")
    st.markdown("---")
    
    st.subheader("Settings")
    ticker = st.selectbox("Ticker", ["AAPL", "AMZN"], 
                         index=0 if st.session_state.get("ticker", "AAPL") == "AAPL" else 1)
    horizon = st.selectbox("Horizon", ["5m", "15m", "30m", "1h", "4h", "1d"], 
                          index=["5m", "15m", "30m", "1h", "4h", "1d"].index(
                              st.session_state.get("horizon", "15m")))
    
    st.session_state.ticker = ticker
    st.session_state.horizon = horizon

# Load config
@st.cache_data
def load_config():
    config_path = Path("conf/config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Settings (already set in sidebar)
ticker = st.session_state.get("ticker", config["ui"]["default_ticker"])
horizon = st.session_state.get("horizon", config["ui"]["default_horizon"])

st.info(f"Building features for **{ticker}** at **{horizon}** horizon")

# Feature toggles
st.subheader("⚙️ Feature Settings")
col1, col2 = st.columns(2)
with col1:
    include_technical = st.checkbox("Include Technical Features", value=True)
    include_vader = st.checkbox("Include VADER Sentiment", value=True)
    include_counts = st.checkbox("Include Word Counts", value=True)

with col2:
    news_lookback = st.text_input("News Lookback", value=config["pipeline"]["news_lookback"])
    news_decay = st.text_input("News Decay Half-Life", value=config["pipeline"]["news_decay_half_life"])

# Load data
@st.cache_data
def load_data():
    try:
        charts = load_all_charts()
        news = load_all_news()
        return charts, news
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None

with st.spinner("Loading data..."):
    df_charts, df_news = load_data()

if df_charts is None or df_news is None:
    st.stop()

# Filter by ticker and horizon
df_bars = df_charts[(df_charts["ticker"] == ticker) & (df_charts["horizon"] == horizon)].copy()
df_news_ticker = df_news[df_news["ticker"] == ticker].copy()

if len(df_bars) == 0:
    st.error(f"No data found for {ticker} {horizon}")
    st.stop()

# Build features
if st.button("🔨 Build Features", type="primary"):
    with st.spinner("Building features..."):
        try:
            # Technical features
            if include_technical:
                df_bars = add_technical_features(df_bars)
                st.success("✅ Technical features added")
            
            # News lexicon features
            if include_vader or include_counts:
                df_news_ticker = add_lexicon_features(df_news_ticker)
                st.success("✅ Lexicon features added")
            
            # Aggregate news to bars
            if include_vader or include_counts:
                df_news_agg = roll_news_to_bars(df_news_ticker, df_bars, 
                                               lookback=news_lookback, 
                                               decay_half_life=news_decay)
                
                # Merge
                df_bars = df_bars.merge(df_news_agg, on=["datetime_gmt", "ticker", "horizon"], how="left")
                st.success("✅ News features aggregated to bars")
            
            # Labels
            df_bars["label"] = make_direction_labels(df_bars, horizon=horizon, forward=1)
            
            # Drop rows with NaN in features or labels
            feature_cols = [col for col in df_bars.columns 
                          if col.startswith("tech_") or col.startswith("news_")]
            feature_cols.append("label")
            
            # Keep only rows where all features and label are non-null
            mask = df_bars[feature_cols].notna().all(axis=1)
            df_bars = df_bars[mask].copy()
            
            st.success(f"✅ Features built! Final dataset: {len(df_bars)} rows")
            
            # Store in session state
            st.session_state[f"features_{ticker}_{horizon}"] = df_bars
            st.session_state[f"feature_cols_{ticker}_{horizon}"] = feature_cols[:-1]  # Exclude label
            
        except Exception as e:
            st.error(f"Error building features: {e}")
            import traceback
            st.code(traceback.format_exc())

# Display preview
if f"features_{ticker}_{horizon}" in st.session_state:
    df_features = st.session_state[f"features_{ticker}_{horizon}"]
    feature_cols = st.session_state[f"feature_cols_{ticker}_{horizon}"]
    
    st.subheader("📊 Feature Preview")
    st.write(f"**Total rows**: {len(df_features)}")
    st.write(f"**Total features**: {len(feature_cols)}")
    
    # Show feature columns
    st.write("**Feature columns**:")
    st.write(", ".join(feature_cols[:20]) + ("..." if len(feature_cols) > 20 else ""))
    
    # Show sample
    st.subheader("📋 Sample Data (10 rows)")
    display_cols = ["datetime_gmt", "ticker", "horizon", "close", "label"] + feature_cols[:10]
    display_cols = [col for col in display_cols if col in df_features.columns]
    st.dataframe(df_features[display_cols].head(10), use_container_width=True)
    
    # Feature statistics
    st.subheader("📈 Feature Statistics")
    st.dataframe(df_features[feature_cols].describe(), use_container_width=True)
    
    # Split info
    train_df, val_df, test_df = time_split(df_features)
    st.info(f"**Splits**: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # Store splits
    st.session_state[f"train_{ticker}_{horizon}"] = train_df
    st.session_state[f"val_{ticker}_{horizon}"] = val_df
    st.session_state[f"test_{ticker}_{horizon}"] = test_df

