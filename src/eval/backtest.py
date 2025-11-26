#Backtesting engine for long/flat trading policy.

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from src.utils.time import parse_duration


def compute_sharpe(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """
    Compute Sharpe ratio.
    
    Args:
        returns: Series of returns
        risk_free_rate: Risk-free rate (annual)
        
    Returns:
        Sharpe ratio
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    # Annualize if needed (assuming daily returns)
    excess_returns = returns - risk_free_rate / 252
    return np.sqrt(252) * excess_returns.mean() / returns.std()


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    """
    Compute maximum drawdown.
    
    Args:
        equity_curve: Series of cumulative equity values
        
    Returns:
        Maximum drawdown (as positive percentage)
    """
    if len(equity_curve) == 0:
        return 0.0
    
    running_max = equity_curve.expanding().max()
    drawdown = (equity_curve - running_max) / running_max
    return abs(drawdown.min())


def backtest_long_flat(df_bars: pd.DataFrame, predictions,
                      probabilities, threshold: float = 0.5,
                      transaction_cost_bps: float = 0.0,
                      initial_capital: float = 10000.0) -> Dict:
    """
    Backtest long/flat policy: go long if p(up) > threshold, else flat.
    
    Args:
        df_bars: DataFrame with columns: datetime_gmt, close
        predictions: Series or array of binary predictions
        probabilities: Series or array of predicted probabilities
        threshold: Probability threshold for going long
        transaction_cost_bps: Transaction cost in basis points (per trade)
        initial_capital: Initial capital
        
    Returns:
        Dictionary with:
            - equity_curve: Series of equity over time
            - roi: Return on investment (as percentage)
            - sharpe: Sharpe ratio
            - max_drawdown: Maximum drawdown
            - hit_rate: Percentage of profitable trades
            - summary: Summary statistics
    """
    df = df_bars.copy()
    df = df.sort_values("datetime_gmt").reset_index(drop=True)
    
    # Align predictions and probabilities
    # Handle both pandas Series and numpy arrays
    if hasattr(predictions, 'values'):
        pred_values = predictions.values[:len(df)]
    else:
        pred_values = predictions[:len(df)] if isinstance(predictions, np.ndarray) else np.array(predictions)[:len(df)]
    
    if hasattr(probabilities, 'values'):
        proba_values = probabilities.values[:len(df)]
    else:
        proba_values = probabilities[:len(df)] if isinstance(probabilities, np.ndarray) else np.array(probabilities)[:len(df)]
    
    df["pred"] = pred_values
    df["proba"] = proba_values
    
    # Trading signals
    df["signal"] = (df["proba"] > threshold).astype(int)
    
    # Compute returns
    df["bar_return"] = df["close"].pct_change()
    df["bar_return"] = df["bar_return"].fillna(0)
    
    # Position returns (long when signal=1, flat when signal=0)
    df["position_return"] = df["signal"] * df["bar_return"]
    
    # Apply transaction costs (when signal changes)
    df["signal_change"] = df["signal"].diff().abs()
    transaction_cost = transaction_cost_bps / 10000.0
    df["position_return"] = df["position_return"] - (df["signal_change"] * transaction_cost)
    
    # Equity curve
    df["equity"] = initial_capital * (1 + df["position_return"]).cumprod()
    
    equity_curve = df["equity"]
    
    # Metrics
    total_return = (equity_curve.iloc[-1] / initial_capital - 1) * 100
    returns_series = df["position_return"]
    sharpe = compute_sharpe(returns_series)
    max_dd = compute_max_drawdown(equity_curve)
    
    # Hit rate (percentage of profitable bars when in position)
    profitable_bars = (df["position_return"] > 0).sum()
    total_bars_in_position = (df["signal"] == 1).sum()
    hit_rate = (profitable_bars / total_bars_in_position * 100) if total_bars_in_position > 0 else 0.0
    
    summary = {
        "roi": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_dd * 100,  # as percentage
        "hit_rate": hit_rate,
        "initial_capital": initial_capital,
        "final_capital": equity_curve.iloc[-1],
        "total_trades": df["signal_change"].sum(),
        "bars_in_position": total_bars_in_position,
        "bars_flat": (df["signal"] == 0).sum()
    }
    
    return {
        "equity_curve": equity_curve,
        "roi": total_return,
        "sharpe": sharpe,
        "max_drawdown": max_dd * 100,
        "hit_rate": hit_rate,
        "summary": summary
    }


def optimize_threshold(df_bars: pd.DataFrame, probabilities: pd.Series,
                      labels: pd.Series, metric: str = "sharpe",
                      transaction_cost_bps: float = 0.0) -> float:
    """
    Optimize threshold on validation set.
    
    Args:
        df_bars: DataFrame with bars
        probabilities: Predicted probabilities
        labels: True labels
        metric: Metric to optimize ("sharpe" or "f1")
        transaction_cost_bps: Transaction cost
        
    Returns:
        Optimal threshold
    """
    thresholds = np.arange(0.3, 0.8, 0.05)
    best_threshold = 0.5
    best_score = -np.inf
    
    for thresh in thresholds:
        predictions = (probabilities > thresh).astype(int)
        
        if metric == "sharpe":
            result = backtest_long_flat(df_bars, predictions, probabilities, 
                                       threshold=thresh, transaction_cost_bps=transaction_cost_bps)
            score = result["sharpe"]
        elif metric == "f1":
            from sklearn.metrics import f1_score
            score = f1_score(labels, predictions, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_threshold = thresh
    
    return best_threshold

