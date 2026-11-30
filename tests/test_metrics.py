import numpy as np
from sklearn.linear_model import LogisticRegression

from src.metrics import (
    analyze_fixed_recall,
    binary_metrics,
    calibrate_estimator,
    choose_f1_threshold,
    evaluate_by_horizon,
    fit_probability_calibrator,
    apply_calibrator,
)


def test_metrics_use_illicit_as_positive_class():
    y = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.9, 0.2, 0.8])
    threshold = choose_f1_threshold(y, probabilities)
    result = binary_metrics(y, probabilities, threshold)
    assert result["pr_auc"] == 1.0
    assert result["roc_auc"] == 1.0
    assert result["f1"] == 1.0
    assert "accuracy" not in result


def test_horizon_metrics_only_include_known_labels():
    y = np.array([0, 1, 2, 0, 1])
    time = np.array([35, 36, 37, 40, 49])
    p = np.array([0.1, 0.9, 0.99, 0.2, 0.8])
    rows = evaluate_by_horizon(y, p, time, threshold=0.5)
    first = rows[0]
    assert first["n"] == 2
    assert first["positives"] == 1
    assert "precision_at_fixed_recall" in first
    assert "threshold_at_fixed_recall" in first
    assert "f1_at_fixed_recall" in first


def test_analyze_fixed_recall_picks_highest_threshold_meeting_target():
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    probabilities = np.array([0.95, 0.9, 0.8, 0.7, 0.2, 0.6, 0.15, 0.1, 0.05, 0.01])
    result = analyze_fixed_recall(y, probabilities, target_recall=0.80)
    assert result["achieved_recall"] >= 0.80
    assert result["threshold_at_fixed_recall"] > 0.2
    assert 0.0 <= result["precision_at_fixed_recall"] <= 1.0
    assert 0.0 <= result["f1_at_fixed_recall"] <= 1.0


def test_probability_calibrator_is_fit_on_validation_scores():
    rng = np.random.default_rng(0)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    raw = np.clip(y + rng.normal(0, 0.15, size=y.size), 0, 1)
    calibrator = fit_probability_calibrator(raw, y)
    calibrated = apply_calibrator(calibrator, raw)
    assert calibrated.shape == raw.shape
    assert np.all((calibrated >= 0) & (calibrated <= 1))


def test_calibrate_estimator_wraps_sklearn_model():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    y[0] = 0
    y[1] = 1
    model = LogisticRegression(max_iter=200).fit(X[:30], y[:30])
    calibrated = calibrate_estimator(model, X[30:], y[30:])
    probs = calibrated.predict_proba(X[30:])[:, 1]
    assert probs.shape == (10,)
    assert np.all((probs >= 0) & (probs <= 1))
