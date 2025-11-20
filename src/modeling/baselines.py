"""Baseline model training: Logistic Regression, Linear SVM, XGBoost."""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
import xgboost as xgb

from src.eval.metrics import compute_all_metrics


def _train_logreg(X_train: np.ndarray, y_train: np.ndarray, 
                  X_val: np.ndarray, y_val: np.ndarray,
                  calibrate: bool = True) -> Tuple[object, StandardScaler]:
    """Train Logistic Regression with hyperparameter tuning."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Simple hyperparameter search
    param_grid = {
        "C": [0.1, 1.0, 10.0],
        "penalty": ["l2"]
    }
    
    base_model = LogisticRegression(max_iter=1000, random_state=42)
    grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    model = grid_search.best_estimator_
    
    if calibrate:
        model = CalibratedClassifierCV(model, method="isotonic", cv=3)
        model.fit(X_train_scaled, y_train)
    
    return model, scaler


def _train_linear_svm(X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray,
                      calibrate: bool = True) -> Tuple[object, StandardScaler]:
    """Train Linear SVM with hyperparameter tuning."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    param_grid = {
        "C": [0.1, 1.0, 10.0]
    }
    
    base_model = SVC(kernel="linear", probability=True, random_state=42)
    grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    model = grid_search.best_estimator_
    
    if calibrate:
        model = CalibratedClassifierCV(model, method="isotonic", cv=3)
        model.fit(X_train_scaled, y_train)
    
    return model, scaler


def _train_xgboost(X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray,
                   calibrate: bool = True) -> Tuple[object, Optional[StandardScaler]]:
    """Train XGBoost with hyperparameter tuning."""
    # XGBoost doesn't need scaling, but we'll keep interface consistent
    scaler = None
    
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [3, 5],
        "learning_rate": [0.01, 0.1]
    }
    
    base_model = xgb.XGBClassifier(random_state=42, eval_metric="logloss")
    grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring="roc_auc", n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    model = grid_search.best_estimator_
    
    if calibrate:
        model = CalibratedClassifierCV(model, method="isotonic", cv=3)
        model.fit(X_train, y_train)
    
    return model, scaler


def train_baselines(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                    feature_cols: List[str], label_col: str = "label",
                    ticker: str = "AAPL", horizon: str = "15m",
                    classifiers: List[str] = None,
                    calibrate: bool = True,
                    save_dir: str = "./models/saved") -> pd.DataFrame:
    """
    Train baseline models and return metrics summary.
    
    Args:
        df_train: Training dataframe
        df_val: Validation dataframe
        df_test: Test dataframe
        feature_cols: List of feature column names
        label_col: Name of label column
        ticker: Ticker symbol
        horizon: Horizon string
        classifiers: List of classifier names to train
        calibrate: Whether to calibrate probabilities
        save_dir: Directory to save models
        
    Returns:
        DataFrame with metrics for each model
    """
    if classifiers is None:
        classifiers = ["logreg", "linear_svm", "xgboost"]
    
    # Prepare data
    X_train = df_train[feature_cols].values
    y_train = df_train[label_col].values
    X_val = df_val[feature_cols].values
    y_val = df_val[label_col].values
    X_test = df_test[feature_cols].values
    y_test = df_test[label_col].values
    
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for clf_name in classifiers:
        print(f"Training {clf_name}...")
        
        try:
            if clf_name == "logreg":
                model, scaler = _train_logreg(X_train, y_train, X_val, y_val, calibrate)
            elif clf_name == "linear_svm":
                model, scaler = _train_linear_svm(X_train, y_train, X_val, y_val, calibrate)
            elif clf_name == "xgboost":
                model, scaler = _train_xgboost(X_train, y_train, X_val, y_val, calibrate)
            else:
                print(f"Unknown classifier: {clf_name}, skipping")
                continue
            
            # Predictions
            if scaler is not None:
                X_val_scaled = scaler.transform(X_val)
                X_test_scaled = scaler.transform(X_test)
            else:
                X_val_scaled = X_val
                X_test_scaled = X_test
            
            y_val_pred = model.predict(X_val_scaled)
            y_val_proba = model.predict_proba(X_val_scaled)[:, 1]
            
            y_test_pred = model.predict(X_test_scaled)
            y_test_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # Metrics
            val_metrics = compute_all_metrics(y_val, y_val_pred, y_val_proba)
            test_metrics = compute_all_metrics(y_test, y_test_pred, y_test_proba)
            
            # Save model
            model_path = save_path / f"{ticker}_{horizon}_{clf_name}.pkl"
            with open(model_path, "wb") as f:
                pickle.dump({
                    "model": model,
                    "scaler": scaler,
                    "feature_cols": feature_cols,
                    "ticker": ticker,
                    "horizon": horizon
                }, f)
            
            # Store results
            result = {
                "model": clf_name,
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_auc": val_metrics["auc"],
                "val_mcc": val_metrics["mcc"],
                "val_brier": val_metrics["brier"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "test_auc": test_metrics["auc"],
                "test_mcc": test_metrics["mcc"],
                "test_brier": test_metrics["brier"]
            }
            results.append(result)
            
        except Exception as e:
            print(f"Error training {clf_name}: {e}")
            continue
    
    return pd.DataFrame(results)

