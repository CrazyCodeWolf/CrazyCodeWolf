"""Common training utilities and metrics."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) == 1:
        return 0.5
    return roc_auc_score(y_true, y_prob)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return brier_score_loss(y_true, y_prob)


def f1_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> float:
    y_pred = (y_prob >= threshold).astype(int)
    return f1_score(y_true, y_pred)


def average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) == 1:
        return float(y_true[0])
    return average_precision_score(y_true, y_prob)


def calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.digitize(y_prob, bins) - 1
    bin_sums = np.bincount(binids, weights=y_prob, minlength=len(bins))
    bin_true = np.bincount(binids, weights=y_true, minlength=len(bins))
    bin_count = np.bincount(binids, minlength=len(bins))
    nonzero = bin_count > 0
    prob_true = bin_true[nonzero] / bin_count[nonzero]
    prob_pred = bin_sums[nonzero] / bin_count[nonzero]
    return prob_true, prob_pred


def compute_backtest_metrics(returns: np.ndarray, risk_free_rate: float = 0.0) -> Dict[str, float]:
    """Compute Sharpe, hit rate, and max drawdown from strategy returns."""
    if returns.size == 0:
        return {"sharpe": 0.0, "hit_rate": 0.0, "max_drawdown": 0.0}
    excess = returns - risk_free_rate / 252
    sharpe = np.mean(excess) / (np.std(excess) + 1e-9) * np.sqrt(252)
    hit_rate = np.mean(returns > 0)
    cumulative = np.cumsum(returns)
    max_drawdown = np.min(cumulative - np.maximum.accumulate(cumulative))
    return {"sharpe": sharpe, "hit_rate": hit_rate, "max_drawdown": max_drawdown}
