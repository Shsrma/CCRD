"""
Comprehensive evaluation metrics module for fraud detection models.
Calculates threshold metrics, curve metrics, and probability calibration scores.
"""

from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    brier_score_loss,
)


def evaluate_fraud_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, Any]:
    """
    Computes comprehensive evaluation metrics for binary fraud classification.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_pred: Hard binary predictions at threshold.
        y_prob: Predicted fraud probabilities [0.0, 1.0].

    Returns:
        Dictionary of formatted metrics.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    brier = float(brier_score_loss(y_true, y_prob))

    # Rate calculations
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "matthews_corrcoef": round(mcc, 4),
        "brier_score": round(brier, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "specificity": round(specificity, 4),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
        "total_evaluated": int(len(y_true)),
        "actual_fraud_count": int(np.sum(y_true)),
        "predicted_fraud_count": int(np.sum(y_pred)),
    }


def threshold_table(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: Sequence[float]
) -> List[Dict[str, Any]]:
    """Operating characteristics at several thresholds."""
    table = []
    for threshold in thresholds:
        metrics = evaluate_fraud_model(y_true, (y_prob >= threshold).astype(int), y_prob)
        keys = ("precision", "recall", "f1_score", "false_positive_rate", "false_negative_rate")
        table.append(
            {
                "threshold": round(float(threshold), 2),
                **{key: metrics[key] for key in keys},
                "confusion_matrix": metrics["confusion_matrix"],
            }
        )
    return table


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray) -> List[Dict[str, Any]]:
    """Mean predicted probability against observed fraud rate, per probability band."""
    edges = [0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    rows = []
    for low, high in zip(edges, edges[1:], strict=False):
        mask = (y_prob >= low) & ((y_prob < high) | (high == 1.0))
        if mask.any():
            rows.append(
                {
                    "band": f"{low:g}-{high:g}",
                    "count": int(mask.sum()),
                    "mean_predicted": round(float(y_prob[mask].mean()), 4),
                    "observed_fraud_rate": round(float(y_true[mask].mean()), 4),
                }
            )
    return rows


def pr_auc_interval(
    y_true: np.ndarray, y_prob: np.ndarray, seed: int, rounds: int = 300
) -> List[float]:
    """95% bootstrap interval of PR-AUC: the test set has only a few hundred fraud cases."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(rounds):
        index = rng.integers(0, len(y_true), len(y_true))
        if y_true[index].any():
            scores.append(average_precision_score(y_true[index], y_prob[index]))
    return [round(float(q), 4) for q in np.percentile(scores, [2.5, 97.5])]
