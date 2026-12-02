"""Random Forest and XGBoost baselines."""

from __future__ import annotations

from pathlib import Path

import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, log_loss
from xgboost import XGBClassifier

from src.features import fit_training_scaler
from src.metrics import choose_f1_threshold, evaluate_by_horizon
from src.splits import TemporalSplit

RF_TREE_CHECKPOINTS = tuple(range(50, 351, 50))


def _safe_n_jobs() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _empty_history() -> dict[str, list[float | int]]:
    return {"x": [], "train_loss": [], "val_pr_auc": []}


def _make_estimator(name: str, y_train: np.ndarray, seed: int, *, warm_start: bool = False):
    positives = max(int(np.sum(y_train == 1)), 1)
    negatives = max(int(np.sum(y_train == 0)), 1)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=50 if warm_start else 350,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=_safe_n_jobs(),
            random_state=seed,
            warm_start=warm_start,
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
            eval_metric=["logloss", "aucpr"],
            tree_method="hist",
            n_jobs=_safe_n_jobs(),
            random_state=seed,
        )
    raise ValueError(f"Unknown classical estimator: {name}")


def _fit_random_forest_with_history(
    estimator: RandomForestClassifier,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[RandomForestClassifier, dict[str, list[float | int]]]:
    history = _empty_history()
    for n_trees in RF_TREE_CHECKPOINTS:
        estimator.set_params(n_estimators=n_trees)
        estimator.fit(x_train, y_train)
        train_prob = estimator.predict_proba(x_train)
        val_prob = estimator.predict_proba(x_val)[:, 1]
        history["x"].append(n_trees)
        history["train_loss"].append(float(log_loss(y_train, train_prob, labels=[0, 1])))
        history["val_pr_auc"].append(float(average_precision_score(y_val, val_prob)))
        print(
            f"Random Forest trees={n_trees} - train log-loss={history['train_loss'][-1]:.4f} "
            f"- val PR-AUC={history['val_pr_auc'][-1]:.4f}"
        )
    return estimator, history


def _fit_xgboost_with_history(
    estimator: XGBClassifier,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[XGBClassifier, dict[str, list[float | int]]]:
    estimator.fit(x_train, y_train, eval_set=[(x_train, y_train), (x_val, y_val)], verbose=False)
    evals = estimator.evals_result()
    train_loss = [float(v) for v in evals["validation_0"]["logloss"]]
    val_key = "aucpr" if "aucpr" in evals["validation_1"] else next(iter(evals["validation_1"]))
    val_pr = [float(v) for v in evals["validation_1"][val_key]]
    n = min(len(train_loss), len(val_pr))
    history = {
        "x": list(range(1, n + 1)),
        "train_loss": train_loss[:n],
        "val_pr_auc": val_pr[:n],
    }
    print(
        f"XGBoost finished {n} boosting rounds - last train logloss={train_loss[-1]:.4f} "
        f"- last val aucpr={val_pr[-1]:.4f}"
    )
    return estimator, history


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
) -> tuple[list[dict], float, float, dict[str, list[float | int]]]:
    """Validate on steps 30-34, refit on steps 1-34, evaluate steps 35-49."""
    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN/Inf; fix before training.")
    early_x, _early_scaler = fit_training_scaler(features, split.early_train)
    y_train = (y[split.early_train] == 1).astype(int)
    y_val = (y[split.validation] == 1).astype(int)
    x_train = early_x[split.early_train]
    x_val = early_x[split.validation]

    if model_name == "random_forest":
        validation_model = _make_estimator(model_name, y[split.early_train], seed, warm_start=True)
        validation_model, history = _fit_random_forest_with_history(
            validation_model, x_train, y_train, x_val, y_val
        )
    elif model_name == "xgboost":
        validation_model = _make_estimator(model_name, y[split.early_train], seed)
        validation_model, history = _fit_xgboost_with_history(
            validation_model, x_train, y_train, x_val, y_val
        )
    else:
        raise ValueError(f"Unknown classical estimator: {model_name}")

    val_prob = validation_model.predict_proba(x_val)[:, 1]
    threshold = choose_f1_threshold(y_val, val_prob)
    val_pr_auc = float(average_precision_score(y_val, val_prob))

    final_x, final_scaler = fit_training_scaler(features, split.final_train)
    final_model = _make_estimator(model_name, y[split.final_train], seed)
    final_model.fit(final_x[split.final_train], (y[split.final_train] == 1).astype(int))
    test_prob = final_model.predict_proba(final_x)[:, 1]
    rows = evaluate_by_horizon(y, test_prob, time_step, threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": final_model,
        "scaler": final_scaler,
        "feature_name": feature_name,
        "threshold": threshold,
    }
    joblib.dump(artifact, output_dir / f"{model_name}_{feature_name}.joblib")
    return rows, val_pr_auc, threshold, history
