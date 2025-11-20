#Streamlit Home page - Landing page with navigation.

import streamlit as st
import yaml
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Stock Prediction Pipeline",
    page_icon="📈",
    layout="wide"
)

# Load config
@st.cache_data
def load_config():
    config_path = Path("conf/config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Initialize session state
if "ticker" not in st.session_state:
    st.session_state.ticker = config["ui"]["default_ticker"]
if "horizon" not in st.session_state:
    st.session_state.horizon = config["ui"]["default_horizon"]

# Sidebar
with st.sidebar:
    st.title("📈 Stock Prediction Pipeline")
    st.markdown("---")
    
    st.subheader("Settings")
    ticker = st.selectbox("Ticker", ["AAPL", "AMZN"], index=0 if config["ui"]["default_ticker"] == "AAPL" else 1)
    horizon = st.selectbox("Horizon", ["5m", "15m", "30m", "1h", "4h", "1d"], 
                          index=["5m", "15m", "30m", "1h", "4h", "1d"].index(config["ui"]["default_horizon"]))
    
    st.session_state.ticker = ticker
    st.session_state.horizon = horizon
    
    st.markdown("---")
    st.info("💡 Use the page selector above to navigate between pages.")

# Main content
st.title("🏠 Stock Prediction Pipeline")
st.markdown("### Time-Aware ML Pipeline for AMZN/AAPL 2018")

# Note: This file is kept for reference. Please run the root-level Home.py instead:
# streamlit run Home.py
st.warning("⚠️ **Note**: You're viewing `app/Home.py`. For the full app with page navigation, please run `streamlit run Home.py` from the project root.")

st.markdown("""
Welcome to the Stock Prediction Pipeline! This application provides a complete workflow for:
- **Data Loading**: Load and preview chart (CSV) and news (JSON) data
- **Feature Engineering**: Build technical and sentiment features
- **Model Training**: Train and compare baseline models (LR, SVM, XGBoost)
- **Backtesting**: Evaluate trading strategies with long/flat policy
- **Inference**: Play through predictions on historical data

### Quick Start

1. **Data Preview**: Start by exploring your data in the Data Preview page
2. **Feature Builder**: Build features for your selected ticker and horizon
3. **Train & Compare**: Train models and compare their performance
4. **Backtest Dashboard**: Evaluate trading strategies
5. **Inference Playback**: Visualize predictions over time

### Current Settings

- **Ticker**: {ticker}
- **Horizon**: {horizon}

Use the sidebar to change these settings, which will be applied across all pages.
""".format(ticker=st.session_state.ticker, horizon=st.session_state.horizon))

st.markdown("---")
st.info("💡 **Tip**: Use the sidebar to navigate between pages and adjust global settings.")

