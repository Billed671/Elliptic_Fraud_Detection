"""Metrics frozen by the proposal: PR-AUC first, F1 and ROC-AUC secondary."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

TARGET_RECALL = 0.90


class _RawProbabilityClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible wrapper that treats X as already-computed P(y=1)."""

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):  # noqa: ANN001, N803
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):  # noqa: ANN001, N803
        p = np.clip(np.asarray(X, dtype=np.float64).reshape(-1), 1e-7, 1.0 - 1e-7)
        return np.column_stack([1.0 - p, p])


def fit_probability_calibrator(probabilities: np.ndarray, y_true: np.ndarray):
    """Fit CalibratedClassifierCV on validation probabilities only.

    Prefers isotonic regression; falls back to sigmoid (Platt) if isotonic
    cannot be fit (too few samples, a single class, or degenerate scores).
    """
    X = np.asarray(probabilities, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    dummy = _RawProbabilityClassifier().fit(X, y)
    if y.size < 4 or np.unique(y).size < 2:
        return dummy
    for method in ("isotonic", "sigmoid"):
        try:
            calibrator = CalibratedClassifierCV(estimator=dummy, method=method, cv="prefit")
            calibrator.fit(X, y)
            calibrator.predict_proba(X[: min(len(X), 8)])
            return calibrator
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
    return dummy


def calibrate_estimator(estimator, X_val: np.ndarray, y_val: np.ndarray):
    """Wrap a fitted classifier with CalibratedClassifierCV on the validation set."""
    y = np.asarray(y_val, dtype=np.int64).reshape(-1)
    if y.size < 4 or np.unique(y).size < 2:
        return estimator
    for method in ("isotonic", "sigmoid"):
        try:
            calibrator = CalibratedClassifierCV(estimator=estimator, method=method, cv="prefit")
            calibrator.fit(X_val, y)
            calibrator.predict_proba(X_val[: min(len(X_val), 8)])
            return calibrator
        except (ValueError, RuntimeError, np.linalg.LinAlgError, AttributeError):
            continue
    return estimator


def apply_calibrator(calibrator, probabilities: np.ndarray) -> np.ndarray:
    X = np.asarray(probabilities, dtype=np.float64).reshape(-1, 1)
    return np.asarray(calibrator.predict_proba(X)[:, 1], dtype=np.float64)


def choose_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Choose a decision threshold on validation data only."""
    if np.unique(y_true).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if thresholds.size == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.nanargmax(f1))])


def analyze_fixed_recall(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    target_recall: float = TARGET_RECALL,
) -> dict[str, float]:
    """Find the highest probability threshold that still achieves ``target_recall``.

    Among thresholds with recall >= the target (e.g. catch 90% of illicit
    transactions), the largest threshold is kept so precision is maximized
    at that recall constraint.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    empty = {
        "precision_at_fixed_recall": float("nan"),
        "f1_at_fixed_recall": float("nan"),
        "threshold_at_fixed_recall": float("nan"),
        "achieved_recall": float("nan"),
        "target_recall": float(target_recall),
    }
    if y_true.size == 0 or int(y_true.sum()) == 0:
        return empty
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if thresholds.size == 0:
        return empty
    feasible = recall[:-1] >= target_recall
    if np.any(feasible):
        idx = int(np.flatnonzero(feasible)[-1])
    else:
        idx = int(np.argmax(recall[:-1]))
    prec = float(precision[idx])
    rec = float(recall[idx])
    f1 = float(0.0 if (prec + rec) == 0 else (2 * prec * rec) / (prec + rec))
    return {
        "precision_at_fixed_recall": prec,
        "f1_at_fixed_recall": f1,
        "threshold_at_fixed_recall": float(thresholds[idx]),
        "achieved_recall": rec,
        "target_recall": float(target_recall),
    }


def binary_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Compute metrics without accuracy; positive class is illicit (label 1)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.size == 0:
        return {
            "n": 0,
            "positives": 0,
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
            "f1": float("nan"),
        }
    positives = int(y_true.sum())
    pr_auc = float(average_precision_score(y_true, probabilities)) if positives else float("nan")
    roc_auc = (
        float(roc_auc_score(y_true, probabilities))
        if np.unique(y_true).size == 2
        else float("nan")
    )
    predicted = (probabilities >= threshold).astype(np.int64)
    return {
        "n": int(y_true.size),
        "positives": positives,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
    }


def evaluate_by_horizon(
    y: np.ndarray,
    probabilities: np.ndarray,
    time_step: np.ndarray,
    threshold: float,
    *,
    target_recall: float = TARGET_RECALL,
) -> list[dict[str, float | int | str]]:
    """Evaluate known labels by forecast horizon after the time-step-34 cutoff."""
    specs = (
        ("1-5 steps ahead", 35, 39),
        ("6-10 steps ahead", 40, 44),
        ("11-15 steps ahead", 45, 49),
        ("all test steps", 35, 49),
    )
    rows: list[dict[str, float | int | str]] = []
    for name, start, end in specs:
        mask = (time_step >= start) & (time_step <= end) & (y != 2)
        truth = (y[mask] == 1).astype(int)
        probs = probabilities[mask]
        values = binary_metrics(truth, probs, threshold)
        fixed = analyze_fixed_recall(truth, probs, target_recall=target_recall)
        rows.append({"horizon": name, **values, **fixed})
    return rows
