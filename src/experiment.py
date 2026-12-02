"""End-to-end experiment orchestration and artifact writing."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_elliptic
from src.features import build_feature_matrices, build_structural_features, fit_training_scaler
from src.models.classical import run_classical_model
from src.plots import plot_confidence_boxplot, plot_model_curves
from src.splits import make_temporal_split

DEFAULT_SEEDS = (42, 123, 456)

CURVE_X_LABELS = {
    "random_forest_raw": "number of trees",
    "random_forest_engineered": "number of trees",
    "xgboost_raw": "boosting iteration",
    "xgboost_engineered": "boosting iteration",
    "node2vec_logistic": "embedding epoch",
    "graphsage": "epoch",
    "h2gcn": "epoch",
}


def _select_torch_device(*, allow_mps: bool):
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if allow_mps:
        if not torch.backends.mps.is_built():
            print(
                "MPS not available because the current PyTorch install was not "
                "built with MPS enabled."
            )
        else:
            print(
                "MPS not available because the current macOS version is not 15.0+ "
                "and/or you do not have an MPS-enabled device on this machine."
            )
    return torch.device("cpu")


def run_experiment(
    *,
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    models: tuple[str, ...] = ("classical", "graphsage", "node2vec", "h2gcn"),
    seed: int | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    graphsage_epochs: int = 20,
    node2vec_epochs: int = 5,
    h2gcn_epochs: int = 20,
) -> Path:
    """Run requested baselines and return the metrics CSV path."""
    output_dir = Path(output_dir)
    model_dir = output_dir / "models"
    report_dir = output_dir / "reports"
    figure_dir = output_dir / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    run_seeds = (seed,) if seed is not None else tuple(seeds)
    graph = load_elliptic(data_dir)
    split = make_temporal_split(graph.y, graph.time_step)
    print(
        "Temporal split | early train (1-29): {:,} | validation (30-34): {:,} | "
        "final train (1-34): {:,} | test (35-49): {:,}".format(
            len(split.early_train), len(split.validation), len(split.final_train), len(split.test)
        )
    )
    print(f"Seeds: {', '.join(str(item) for item in run_seeds)}")

    raw_plus_time = engineered = None
    if "classical" in models:
        structural = build_structural_features(graph)
        raw_plus_time, engineered = build_feature_matrices(graph, structural)

    rows: list[dict] = []
    validation_scores: dict[str, float] = {}
    thresholds: dict[str, float] = {}
    histories: dict[str, dict[int, dict[str, list]]] = defaultdict(dict)
    scores_by_model: dict[str, dict[int, float]] = defaultdict(dict)

    for run_seed in run_seeds:
        print(f"\n######## seed {run_seed} ########")
        if "classical" in models:
            assert raw_plus_time is not None and engineered is not None
            for estimator in ("random_forest", "xgboost"):
                for feature_name, features in (
                    ("raw", raw_plus_time),
                    ("engineered", engineered),
                ):
                    name = f"{estimator}_{feature_name}"
                    print(f"\n=== {name} | seed {run_seed} ===")
                    model_rows, val_score, threshold, history = run_classical_model(
                        model_name=estimator,
                        feature_name=feature_name,
                        features=features,
                        y=graph.y,
                        time_step=graph.time_step,
                        split=split,
                        output_dir=model_dir,
                        seed=run_seed,
                    )
                    validation_scores[name] = val_score
                    thresholds[name] = threshold
                    histories[name][run_seed] = history
                    scores_by_model[name][run_seed] = val_score
                    rows.extend({"seed": run_seed, "model": name, **row} for row in model_rows)
                    print(f"Validation PR-AUC: {val_score:.4f} | F1 threshold: {threshold:.4f}")

        if "node2vec" in models:
            print(f"\n=== node2vec_logistic | seed {run_seed} ===")
            from src.models.node2vec import run_node2vec

            device = _select_torch_device(allow_mps=False)
            print(f"Used device for Node2Vec: {device}")
            model_rows, val_score, threshold, history = run_node2vec(
                edge_index=graph.edge_index,
                num_nodes=graph.num_nodes,
                y=graph.y,
                time_step=graph.time_step,
                split=split,
                output_dir=model_dir,
                device=device,
                seed=run_seed,
                epochs=node2vec_epochs,
            )
            validation_scores["node2vec_logistic"] = val_score
            thresholds["node2vec_logistic"] = threshold
            histories["node2vec_logistic"][run_seed] = history
            scores_by_model["node2vec_logistic"][run_seed] = val_score
            rows.extend({"seed": run_seed, "model": "node2vec_logistic", **row} for row in model_rows)
            print(f"Validation PR-AUC: {val_score:.4f} | F1 threshold: {threshold:.4f}")

        if "graphsage" in models:
            print(f"\n=== graphsage | seed {run_seed} ===")
            from src.models.graphsage import run_graphsage

            early_x, _ = fit_training_scaler(graph.x, split.early_train)
            final_x, _ = fit_training_scaler(graph.x, split.final_train)
            device = _select_torch_device(allow_mps=True)
            print(f"Used device for GraphSAGE: {device}")
            model_rows, val_score, threshold, best_epoch, history = run_graphsage(
                validation_x=early_x,
                final_x=final_x,
                edge_index=graph.edge_index,
                y=graph.y,
                time_step=graph.time_step,
                split=split,
                output_dir=model_dir,
                device=device,
                seed=run_seed,
                epochs=graphsage_epochs,
            )
            validation_scores["graphsage"] = val_score
            thresholds["graphsage"] = threshold
            histories["graphsage"][run_seed] = history
            scores_by_model["graphsage"][run_seed] = val_score
            rows.extend({"seed": run_seed, "model": "graphsage", **row} for row in model_rows)
            print(f"Validation PR-AUC: {val_score:.4f} | best epoch: {best_epoch}")

        if "h2gcn" in models:
            print(f"\n=== h2gcn | seed {run_seed} ===")
            from src.models.h2gcn import run_h2gcn

            early_x, _ = fit_training_scaler(graph.x, split.early_train)
            final_x, _ = fit_training_scaler(graph.x, split.final_train)
            device = _select_torch_device(allow_mps=False)
            print(f"Used device for H2GCN: {device}")
            model_rows, val_score, threshold, best_epoch, history = run_h2gcn(
                validation_x=early_x,
                final_x=final_x,
                edge_index=graph.edge_index,
                y=graph.y,
                time_step=graph.time_step,
                split=split,
                output_dir=model_dir,
                device=device,
                seed=run_seed,
                epochs=h2gcn_epochs,
            )
            validation_scores["h2gcn"] = val_score
            thresholds["h2gcn"] = threshold
            histories["h2gcn"][run_seed] = history
            scores_by_model["h2gcn"][run_seed] = val_score
            rows.extend({"seed": run_seed, "model": "h2gcn", **row} for row in model_rows)
            print(f"Validation PR-AUC: {val_score:.4f} | best epoch: {best_epoch}")

    figure_paths: dict[str, str] = {}
    for name, seed_histories in histories.items():
        curve_path = figure_dir / f"{name}_curves.png"
        plot_model_curves(name, seed_histories, CURVE_X_LABELS.get(name, "step"), curve_path)
        figure_paths[f"{name}_curves"] = str(curve_path)
        print(f"Wrote {curve_path}")
    confidence_path = figure_dir / "confidence_intervals.png"
    if scores_by_model:
        plot_confidence_boxplot(dict(scores_by_model), confidence_path)
        figure_paths["confidence_intervals"] = str(confidence_path)
        print(f"Wrote {confidence_path}")

    ml_scores = [
        score for name, score in validation_scores.items() if name.startswith(("random_forest", "xgboost"))
    ]
    fallback_triggered = bool(
        "graphsage" in validation_scores and ml_scores and validation_scores["graphsage"] < max(ml_scores)
    )
    summary = {
        "seeds": list(run_seeds),
        "split": {
            "early_train_steps": [1, 29],
            "validation_steps": [30, 34],
            "final_train_steps": [1, 34],
            "test_steps": [35, 49],
            "horizons": {"1-5": [35, 39], "6-10": [40, 44], "11-15": [45, 49]},
        },
        "validation_pr_auc": validation_scores,
        "validation_pr_auc_by_seed": {
            name: {str(seed_i): score for seed_i, score in seed_map.items()}
            for name, seed_map in scores_by_model.items()
        },
        "f1_thresholds_from_validation": thresholds,
        "graphsage_fallback_triggered": fallback_triggered,
        "fallback_rule": "Trigger when GraphSAGE validation PR-AUC is below the best classical ML validation PR-AUC.",
        "figures": figure_paths,
        "class_counts": {
            "illicit": int(np.sum(graph.y == 1)),
            "licit": int(np.sum(graph.y == 0)),
            "unknown": int(np.sum(graph.y == 2)),
        },
    }

    metrics_csv = report_dir / "metrics_by_horizon.csv"
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(metrics_csv, index=False)
    (report_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== Test results (PR-AUC is primary) ===")
    if not metrics_df.empty:
        print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved reports to: {report_dir}")
    if figure_paths:
        print(f"Saved figures to: {figure_dir}")
    if fallback_triggered:
        print("FALLBACK: GraphSAGE validation PR-AUC is below the best classical ML baseline.")
    return metrics_csv
