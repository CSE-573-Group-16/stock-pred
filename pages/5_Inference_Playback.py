#Streamlit page 5: Inference Playback.

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Page config
st.set_page_config(
    page_title="Inference Playback",
    page_icon="▶️",
    layout="wide"
)

st.title("▶️ Inference Playback")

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

# Get settings
ticker = st.session_state.get("ticker", "AAPL")
horizon = st.session_state.get("horizon", "15m")

# Check prerequisites
if f"test_{ticker}_{horizon}" not in st.session_state:
    st.warning("⚠️ Please train models first in the Train & Compare page.")
    st.stop()

test_df = st.session_state[f"test_{ticker}_{horizon}"]
test_proba = st.session_state.get(f"test_proba_{ticker}_{horizon}")

if test_proba is None:
    st.warning("⚠️ Please train models first to get predictions.")
    st.stop()

# Settings
st.subheader("⚙️ Playback Settings")
col1, col2 = st.columns(2)
with col1:
    start_date = st.date_input("Start Date", value=test_df["datetime_gmt"].min().date())
    end_date = st.date_input("End Date", value=test_df["datetime_gmt"].max().date())

with col2:
    threshold = st.slider("Probability Threshold", 0.0, 1.0, 0.5, 0.01)
    playback_speed = st.selectbox("Playback Speed", [1, 5, 10, 20], index=1)

# Filter by date range
test_df_filtered = test_df[
    (test_df["datetime_gmt"].dt.date >= start_date) &
    (test_df["datetime_gmt"].dt.date <= end_date)
].copy()

if len(test_df_filtered) == 0:
    st.error("No data in selected date range.")
    st.stop()

# Align probabilities
test_proba_filtered = test_proba[:len(test_df_filtered)]
test_pred_filtered = (test_proba_filtered > threshold).astype(int)

# Get news features if available
news_cols = [col for col in test_df_filtered.columns if col.startswith("news_")]
has_news = len(news_cols) > 0

# Main visualization
st.subheader("📊 Price Chart with Predictions")

# Create figure
fig = go.Figure()

# Price line
fig.add_trace(go.Scatter(
    x=test_df_filtered["datetime_gmt"],
    y=test_df_filtered["close"],
    mode='lines',
    name='Close Price',
    line=dict(color='blue', width=2)
))

# Actual moves (up/down)
actual_up = test_df_filtered["label"] == 1
actual_down = test_df_filtered["label"] == 0

fig.add_trace(go.Scatter(
    x=test_df_filtered[actual_up]["datetime_gmt"],
    y=test_df_filtered[actual_up]["close"],
    mode='markers',
    name='Actual Up',
    marker=dict(color='green', size=8, symbol='triangle-up')
))

fig.add_trace(go.Scatter(
    x=test_df_filtered[actual_down]["datetime_gmt"],
    y=test_df_filtered[actual_down]["close"],
    mode='markers',
    name='Actual Down',
    marker=dict(color='red', size=8, symbol='triangle-down')
))

# Predictions
pred_long = test_pred_filtered == 1
fig.add_trace(go.Scatter(
    x=test_df_filtered[pred_long]["datetime_gmt"],
    y=test_df_filtered[pred_long]["close"],
    mode='markers',
    name='Predicted Long',
    marker=dict(color='orange', size=6, symbol='circle', opacity=0.6)
))

fig.update_layout(
    title=f"{ticker} {horizon} - Price with Predictions",
    xaxis_title="Date",
    yaxis_title="Close Price ($)",
    hovermode='x unified',
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# Interactive playback
st.subheader("🎮 Interactive Playback")

# Select bar to view
bar_idx = st.slider("Select Bar", 0, len(test_df_filtered) - 1, 0)

if bar_idx < len(test_df_filtered):
    bar_data = test_df_filtered.iloc[bar_idx]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Bar Time", str(bar_data["datetime_gmt"]))
        st.metric("Close Price", f"${bar_data['close']:.2f}")
        st.metric("Predicted Probability", f"{test_proba_filtered[bar_idx]:.3f}")
    
    with col2:
        prediction = "LONG" if test_pred_filtered[bar_idx] == 1 else "FLAT"
        st.metric("Prediction", prediction)
        actual_move = "UP" if bar_data["label"] == 1 else "DOWN"
        st.metric("Actual Move", actual_move)
        correct = "✅" if (test_pred_filtered[bar_idx] == 1 and bar_data["label"] == 1) or \
                        (test_pred_filtered[bar_idx] == 0 and bar_data["label"] == 0) else "❌"
        st.metric("Correct", correct)
    
    with col3:
        if has_news:
            st.write("**News Features:**")
            news_data = {col: bar_data[col] for col in news_cols if not pd.isna(bar_data[col])}
            if news_data:
                for key, val in list(news_data.items())[:5]:
                    st.write(f"- {key}: {val:.3f}" if isinstance(val, (int, float)) else f"- {key}: {val}")
            else:
                st.write("No news in window")
        else:
            st.write("No news features available")

# Summary statistics
st.subheader("📊 Summary Statistics")
col1, col2, col3, col4 = st.columns(4)

total_bars = len(test_df_filtered)
long_signals = (test_pred_filtered == 1).sum()
correct_predictions = ((test_pred_filtered == 1) & (test_df_filtered["label"] == 1)).sum() + \
                      ((test_pred_filtered == 0) & (test_df_filtered["label"] == 0)).sum()

col1.metric("Total Bars", total_bars)
col2.metric("Long Signals", long_signals)
col3.metric("Accuracy", f"{(correct_predictions / total_bars * 100):.2f}%")
col4.metric("Avg Probability", f"{test_proba_filtered.mean():.3f}")

