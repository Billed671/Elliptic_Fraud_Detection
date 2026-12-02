from pathlib import Path

from src.plots import plot_confidence_boxplot, plot_model_curves


def test_plot_functions_write_pngs(tmp_path: Path):
    histories = {
        42: {"x": [1, 2, 3], "train_loss": [1.0, 0.8, 0.6], "val_pr_auc": [0.2, 0.4, 0.5]},
        123: {"x": [1, 2, 3], "train_loss": [1.1, 0.9, 0.7], "val_pr_auc": [0.25, 0.35, 0.45]},
        456: {"x": [1, 2, 3], "train_loss": [0.9, 0.7, 0.5], "val_pr_auc": [0.3, 0.5, 0.6]},
    }
    curve_path = tmp_path / "h2gcn_curves.png"
    plot_model_curves("h2gcn", histories, "epoch", curve_path)
    assert curve_path.is_file()
    assert curve_path.stat().st_size > 0

    scores = {
        "random_forest_raw": {42: 0.41, 123: 0.44, 456: 0.40},
        "xgboost_raw": {42: 0.50, 123: 0.52, 456: 0.48},
        "node2vec_logistic": {42: 0.33, 123: 0.31, 456: 0.36},
        "graphsage": {42: 0.38, 123: 0.37, 456: 0.39},
        "h2gcn": {42: 0.46, 123: 0.47, 456: 0.45},
    }
    box_path = tmp_path / "confidence_intervals.png"
    plot_confidence_boxplot(scores, box_path)
    assert box_path.is_file()
    assert box_path.stat().st_size > 0
