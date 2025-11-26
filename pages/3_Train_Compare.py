#Streamlit page 3: Train & Compare Models.

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import sys
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.calibration import calibration_curve

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.modeling.baselines import train_baselines
from src.eval.metrics import compute_all_metrics, compute_confusion_matrix
import yaml

# Page config
st.set_page_config(
    page_title="Train & Compare",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Train & Compare Models")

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

# Check if features are built
if f"features_{ticker}_{horizon}" not in st.session_state:
    st.warning("⚠️ Please build features first in the Feature Builder page.")
    st.stop()

df_features = st.session_state[f"features_{ticker}_{horizon}"]
feature_cols = st.session_state[f"feature_cols_{ticker}_{horizon}"]
train_df = st.session_state[f"train_{ticker}_{horizon}"]
val_df = st.session_state[f"val_{ticker}_{horizon}"]
test_df = st.session_state[f"test_{ticker}_{horizon}"]

# Load config
@st.cache_data
def load_config():
    config_path = Path("conf/config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

config = load_config()

# Model selection
st.subheader("⚙️ Training Settings")
classifiers = st.multiselect(
    "Select Classifiers",
    ["logreg", "linear_svm", "xgboost"],
    default=config["modeling"]["classifiers"]
)
calibrate = st.checkbox("Calibrate Probabilities", value=config["modeling"]["calibration"])

# Train models
if st.button("🚀 Train Models", type="primary"):
    with st.spinner("Training models..."):
        try:
            metrics_df = train_baselines(
                train_df, val_df, test_df,
                feature_cols, label_col="label",
                ticker=ticker, horizon=horizon,
                classifiers=classifiers,
                calibrate=calibrate
            )
            
            st.session_state[f"metrics_{ticker}_{horizon}"] = metrics_df
            st.success("✅ Models trained successfully!")
            
        except Exception as e:
            st.error(f"Error training models: {e}")
            import traceback
            st.code(traceback.format_exc())

# Display results
if f"metrics_{ticker}_{horizon}" in st.session_state:
    metrics_df = st.session_state[f"metrics_{ticker}_{horizon}"]
    
    st.subheader("📊 Model Comparison")
    st.dataframe(metrics_df, use_container_width=True)
    
    # Find best model by validation AUC
    best_model = metrics_df.loc[metrics_df["val_auc"].idxmax(), "model"]
    st.info(f"🏆 Best Model (by Val AUC): **{best_model}**")
    
    # Load best model
    model_path = Path(f"models/saved/{ticker}_{horizon}_{best_model}.pkl")
    if model_path.exists():
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)
        
        model = model_data["model"]
        scaler = model_data["scaler"]
        
        # Prepare test data
        X_test = test_df[feature_cols].values
        y_test = test_df["label"].values
        
        if scaler is not None:
            X_test_scaled = scaler.transform(X_test)
        else:
            X_test_scaled = X_test
        
        # Predictions
        y_test_pred = model.predict(X_test_scaled)
        y_test_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Confusion Matrix
        st.subheader("📊 Confusion Matrix (Best Model on Test)")
        cm = confusion_matrix(y_test, y_test_pred)
        fig = px.imshow(cm, text_auto=True, aspect="auto",
                       labels=dict(x="Predicted", y="Actual"),
                       x=["Down", "Up"], y=["Down", "Up"])
        st.plotly_chart(fig, use_container_width=True)
        
        # ROC Curve
        st.subheader("📈 ROC Curve (Best Model on Test)")
        fpr, tpr, _ = roc_curve(y_test, y_test_proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random', line=dict(dash='dash')))
        fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                         title="ROC Curve")
        st.plotly_chart(fig, use_container_width=True)
        
        # Calibration Curve
        st.subheader("📉 Calibration Curve (Best Model on Test)")
        prob_true, prob_pred = calibration_curve(y_test, y_test_proba, n_bins=10)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode='lines+markers', name='Model'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Perfect', line=dict(dash='dash')))
        fig.update_layout(xaxis_title="Mean Predicted Probability", yaxis_title="Fraction of Positives",
                         title="Calibration Curve")
        st.plotly_chart(fig, use_container_width=True)
        
        # Store for backtest
        st.session_state[f"best_model_{ticker}_{horizon}"] = best_model
        st.session_state[f"test_proba_{ticker}_{horizon}"] = y_test_proba
        st.session_state[f"test_pred_{ticker}_{horizon}"] = y_test_pred

