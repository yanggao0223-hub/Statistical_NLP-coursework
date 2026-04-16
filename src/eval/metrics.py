from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    labels = labels.astype(np.float64)
    probs = probs.astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        left = bin_edges[i]
        right = bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)
        if not np.any(mask):
            continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += np.abs(acc - conf) * mask.mean()
    return float(ece)


def classification_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
        "ece": expected_calibration_error(labels, probs),
    }
    if len(np.unique(labels)) > 1:
        metrics["aupr"] = float(average_precision_score(labels, probs))
    else:
        metrics["aupr"] = 0.0
    return metrics


def select_best_threshold(labels: np.ndarray, probs: np.ndarray, thresholds: Iterable[float] | None = None) -> Tuple[float, Dict[str, float]]:
    if thresholds is None:
        thresholds = np.arange(0.05, 0.951, 0.01)
    best_threshold = 0.5
    best_metrics = classification_metrics(labels, probs, threshold=best_threshold)
    for threshold in thresholds:
        current = classification_metrics(labels, probs, threshold=float(threshold))
        if current["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = current
    return best_threshold, best_metrics
