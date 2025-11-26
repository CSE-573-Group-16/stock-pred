#Streamlit page 4: Backtest Dashboard.

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import plotly.express as px
import plotly.graph_objects as go

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.eval.backtest import backtest_long_flat, optimize_threshold
import yaml

# Page config
st.set_page_config(
    page_title="Backtest Dashboard",
    page_icon="📉",
    layout="wide"
)

st.title("📉 Backtest Dashboard")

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
test_pred = st.session_state.get(f"test_pred_{ticker}_{horizon}")

if test_proba is None:
    st.warning("⚠️ Please train models first to get predictions.")
    st.stop()

# Load config
@st.cache_data
def load_config():
    config_path = Path("conf/config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Settings
st.subheader("⚙️ Backtest Settings")
col1, col2 = st.columns(2)
with col1:
    transaction_cost_bps = st.number_input("Transaction Cost (bps)", value=float(config["backtest"]["transaction_cost_bps"]), min_value=0.0)
    initial_capital = st.number_input("Initial Capital ($)", value=10000.0, min_value=1000.0)

with col2:
    optimize_thresh = st.checkbox("Optimize Threshold", value=True)
    if optimize_thresh:
        metric = st.selectbox("Optimization Metric", ["sharpe", "f1"], 
                             index=0 if config["backtest"]["optimize_metric"] == "sharpe" else 1)
    else:
        metric = None

# Optimize threshold
if optimize_thresh and st.button("🔍 Optimize Threshold"):
    with st.spinner("Optimizing threshold..."):
        try:
            optimal_thresh = optimize_threshold(
                test_df, test_proba, test_df["label"].values,
                metric=metric, transaction_cost_bps=transaction_cost_bps
            )
            st.session_state[f"optimal_thresh_{ticker}_{horizon}"] = optimal_thresh
            st.success(f"✅ Optimal threshold: {optimal_thresh:.3f}")
        except Exception as e:
            st.error(f"Error optimizing threshold: {e}")

# Threshold slider
optimal_thresh = st.session_state.get(f"optimal_thresh_{ticker}_{horizon}", 0.5)
threshold = st.slider("Probability Threshold", 0.0, 1.0, float(optimal_thresh), 0.01)

# Run backtest
if st.button("🚀 Run Backtest", type="primary"):
    with st.spinner("Running backtest..."):
        try:
            # Use threshold to create predictions
            predictions = (test_proba > threshold).astype(int)
            
            result = backtest_long_flat(
                test_df, predictions, test_proba,
                threshold=threshold,
                transaction_cost_bps=transaction_cost_bps,
                initial_capital=initial_capital
            )
            
            st.session_state[f"backtest_result_{ticker}_{horizon}"] = result
            st.success("✅ Backtest completed!")
            
        except Exception as e:
            st.error(f"Error running backtest: {e}")
            import traceback
            st.code(traceback.format_exc())

# Display results
if f"backtest_result_{ticker}_{horizon}" in st.session_state:
    result = st.session_state[f"backtest_result_{ticker}_{horizon}"]
    
    # Summary metrics
    st.subheader("📊 Backtest Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROI", f"{result['roi']:.2f}%")
    col2.metric("Sharpe Ratio", f"{result['sharpe']:.3f}")
    col3.metric("Max Drawdown", f"{result['max_drawdown']:.2f}%")
    col4.metric("Hit Rate", f"{result['hit_rate']:.2f}%")
    
    # Equity curve
    st.subheader("📈 Equity Curve")
    equity_df = pd.DataFrame({
        "datetime": test_df["datetime_gmt"].values[:len(result["equity_curve"])],
        "equity": result["equity_curve"].values
    })
    fig = px.line(equity_df, x="datetime", y="equity", 
                 title="Equity Curve Over Time",
                 labels={"datetime": "Date", "equity": "Equity ($)"})
    st.plotly_chart(fig, use_container_width=True)
    
    # Drawdown chart
    st.subheader("📉 Drawdown Chart")
    running_max = equity_df["equity"].expanding().max()
    drawdown = (equity_df["equity"] - running_max) / running_max * 100
    drawdown_df = pd.DataFrame({
        "datetime": equity_df["datetime"],
        "drawdown": drawdown
    })
    fig = px.area(drawdown_df, x="datetime", y="drawdown",
                 title="Drawdown Over Time",
                 labels={"datetime": "Date", "drawdown": "Drawdown (%)"})
    fig.update_layout(yaxis_range=[drawdown.min() - 1, 1])
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed summary
    st.subheader("📋 Detailed Summary")
    summary = result["summary"]
    st.json(summary)

