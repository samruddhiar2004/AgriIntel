"""Farmer-aware and chronological validation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class ChronologicalSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray
    cutoff_date: str


def make_chronological_split(
    df: pd.DataFrame,
    date_col: str = "date",
    test_fraction: float = 0.25,
) -> ChronologicalSplit:
    """Split strictly forward in time so test dates occur after train dates."""
    unique_dates = sorted(df[date_col].unique())
    split_pos = max(1, int(len(unique_dates) * (1.0 - test_fraction)))
    cutoff_date = str(unique_dates[split_pos - 1])
    train_mask = df[date_col] <= cutoff_date
    test_mask = df[date_col] > cutoff_date
    return ChronologicalSplit(
        train_idx=np.where(train_mask.to_numpy())[0],
        test_idx=np.where(test_mask.to_numpy())[0],
        cutoff_date=cutoff_date,
    )


def make_farmer_group_folds(
    y: np.ndarray,
    farmer_groups: np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified farmer-grouped folds (zero farmer overlap across splits)."""
    n_unique_groups = len(np.unique(farmer_groups))
    k = min(n_splits, n_unique_groups)
    sgkf = StratifiedGroupKFold(n_splits=k)
    folds = []
    for tr, va in sgkf.split(np.zeros(len(y)), y, groups=farmer_groups):
        folds.append((tr, va))
    return folds


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute binned Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 4)


def compute_binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Compute standard discrimination and probability calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    has_both = len(np.unique(y_true)) > 1
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else 0.0,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else 0.0,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": expected_calibration_error(y_true, y_prob),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "n_samples": int(len(y_true)),
    }
