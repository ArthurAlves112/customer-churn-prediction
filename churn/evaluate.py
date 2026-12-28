"""Metrics shared by training and the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def score_predictions(actual, probability, threshold: float) -> dict:
    """Threshold metrics (accuracy to F1) plus ranking and probability-quality metrics."""
    actual, probability = np.asarray(actual), np.asarray(probability)
    flagged = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, flagged, labels=[0, 1]).ravel().tolist()
    both_classes = 0 < actual.sum() < len(actual)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(actual, flagged)),
        "precision": float(precision_score(actual, flagged, zero_division=0)),
        "recall": float(recall_score(actual, flagged, zero_division=0)),
        "f1": float(f1_score(actual, flagged, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability)) if both_classes else None,
        "pr_auc": float(average_precision_score(actual, probability)) if both_classes else None,
        "brier": float(brier_score_loss(actual, probability)) if both_classes else None,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def best_f1_threshold(actual, probability) -> float:
    precision, recall, thresholds = precision_recall_curve(actual, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def bootstrap_interval(actual, metric, *probabilities, repeats=1000, seed=42) -> list[float]:
    """95% interval for a metric, from re-drawing the customers with replacement."""
    actual = np.asarray(actual)
    arrays = [np.asarray(p) for p in probabilities]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        rows = rng.integers(0, len(actual), len(actual))
        if 0 < actual[rows].sum() < len(rows):
            values.append(metric(actual[rows], *(a[rows] for a in arrays)))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def calibration_table(actual, probability, bins: int = 10) -> pd.DataFrame:
    """Predicted versus actual churn in equal-sized groups, from lowest to highest risk."""
    frame = pd.DataFrame({"Predicted": np.asarray(probability), "Actual": np.asarray(actual)})
    groups = pd.qcut(frame["Predicted"].rank(method="first"), bins, labels=False)
    return frame.groupby(groups).agg(
        Predicted=("Predicted", "mean"), Actual=("Actual", "mean"), Customers=("Actual", "size")
    )


def campaign_value(
    actual, probability, thresholds, contact_cost: float, saved_value: float, success_rate: float
) -> pd.DataFrame:
    """Net value of contacting everyone at or above each threshold, under stated assumptions."""
    actual, probability = np.asarray(actual), np.asarray(probability)
    rows = []
    for threshold in thresholds:
        flagged = probability >= threshold
        reached = int(actual[flagged].sum())
        rows.append(
            {
                "Threshold": float(threshold),
                "Contacted": int(flagged.sum()),
                "Churners reached": reached,
                "Net value": reached * success_rate * saved_value - flagged.sum() * contact_cost,
            }
        )
    return pd.DataFrame(rows)
