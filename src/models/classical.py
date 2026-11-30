"""Random Forest and XGBoost baselines."""

from __future__ import annotations

from pathlib import Path

import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from xgboost import XGBClassifier

from src.features import fit_training_scaler
from src.metrics import calibrate_estimator, choose_f1_threshold, evaluate_by_horizon
from src.splits import TemporalSplit


def _safe_n_jobs() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _make_estimator(name: str, y_train: np.ndarray, seed: int):
    positives = max(int(np.sum(y_train == 1)), 1)
    negatives = max(int(np.sum(y_train == 0)), 1)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=350,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=_safe_n_jobs(),
            random_state=seed,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            min_child_weight=2,
            scale_pos_weight=negatives / positives,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=_safe_n_jobs(),
            random_state=seed,
        )
    raise ValueError(f"Unknown classical estimator: {name}")


def run_classical_model(
    *,
    model_name: str,
    feature_name: str,
    features: np.ndarray,
    y: np.ndarray,
    time_step: np.ndarray,
    split: TemporalSplit,
    output_dir: Path,
    seed: int,
    evaluate_test: bool = True,
    save_artifact: bool = True,
) -> dict:
    """Train on the split's early window, calibrate on validation, optionally refit."""
    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN/Inf; fix before training.")
    early_x, _early_scaler = fit_training_scaler(features, split.early_train)
    validation_model = _make_estimator(model_name, y[split.early_train], seed)
    val_truth = (y[split.validation] == 1).astype(int)
    validation_model.fit(early_x[split.early_train], (y[split.early_train] == 1).astype(int))
    calibrated_val = calibrate_estimator(
        validation_model, early_x[split.validation], val_truth
    )
    val_prob = calibrated_val.predict_proba(early_x[split.validation])[:, 1]
    threshold = choose_f1_threshold(val_truth, val_prob)
    val_pr_auc = float(average_precision_score(val_truth, val_prob))
    val_f1 = float(f1_score(val_truth, (val_prob >= threshold).astype(int), zero_division=0))

    rows: list[dict] = []
    if evaluate_test:
        final_x, final_scaler = fit_training_scaler(features, split.final_train)
        final_model = _make_estimator(model_name, y[split.final_train], seed)
        final_model.fit(final_x[split.final_train], (y[split.final_train] == 1).astype(int))
        calibrated = calibrate_estimator(final_model, final_x[split.validation], val_truth)
        test_prob = calibrated.predict_proba(final_x)[:, 1]
        rows = evaluate_by_horizon(y, test_prob, time_step, threshold)
        if save_artifact:
            output_dir.mkdir(parents=True, exist_ok=True)
            artifact = {
                "model": calibrated,
                "scaler": final_scaler,
                "feature_name": feature_name,
                "threshold": threshold,
            }
            joblib.dump(artifact, output_dir / f"{model_name}_{feature_name}.joblib")

    return {
        "rows": rows,
        "val_pr_auc": val_pr_auc,
        "val_f1": val_f1,
        "threshold": threshold,
    }
