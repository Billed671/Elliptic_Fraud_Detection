"""End-to-end experiment orchestration and artifact writing."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_elliptic
from src.features import build_feature_matrices, build_structural_features, fit_training_scaler
from src.metrics import TARGET_RECALL
from src.models.classical import run_classical_model
from src.splits import EXPANDING_WINDOW_SPECS, make_expanding_window_folds, make_final_temporal_split

DEFAULT_SEEDS = (42, 123, 456)

HETEROPHILY_NOTE = (
    "Heterophily note: GraphSAGE is a simple homophily-oriented message-passing "
    "baseline. Elliptic is often heterophilous (illicit nodes mix with licit "
    "neighbors), so H2GCN or FAGCN would be the next logical architecture step "
    "for this dataset."
)


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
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


def _classical_specs(raw_plus_time, engineered):
    for estimator in ("random_forest", "xgboost"):
        for feature_name, features in (("raw", raw_plus_time), ("engineered", engineered)):
            yield f"{estimator}_{feature_name}", estimator, feature_name, features


def run_experiment(
    *,
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    models: tuple[str, ...] = ("classical", "graphsage", "node2vec"),
    seed: int | None = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    graphsage_epochs: int = 20,
    node2vec_epochs: int = 5,
) -> Path:
    """Run requested baselines with expanding-window CV, calibration, and multi-seed CIs."""
    output_dir = Path(output_dir)
    model_dir = output_dir / "models"
    report_dir = output_dir / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    run_seeds = (seed,) if seed is not None else tuple(seeds)
    graph = load_elliptic(data_dir)
    folds = make_expanding_window_folds(graph.y, graph.time_step)
    final_split = make_final_temporal_split(graph.y, graph.time_step)
    print("Time-series CV (expanding window):")
    for fold in folds:
        print(
            f"  {fold.name}: train 1-{fold.train_end} "
            f"({len(fold.split.early_train):,} labeled) | "
            f"validate {fold.val_start}-{fold.val_end} "
            f"({len(fold.split.validation):,} labeled)"
        )
    print(
        "Final split | early train (1-30): {:,} | validation (31-34): {:,} | "
        "final train (1-34): {:,} | test (35-49): {:,}".format(
            len(final_split.early_train),
            len(final_split.validation),
            len(final_split.final_train),
            len(final_split.test),
        )
    )

    raw_plus_time = engineered = None
    if "classical" in models:
        structural = build_structural_features(graph)
        raw_plus_time, engineered = build_feature_matrices(graph, structural)

    test_rows: list[dict] = []
    val_records: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: {"pr_auc": [], "f1": []})
    )
    test_records: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    graphsage_val_means: list[float] = []
    classical_val_means: list[float] = []

    for run_seed in run_seeds:
        print(f"\n######## seed {run_seed} ########")
        seed_dir = model_dir / f"seed_{run_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        node2vec_embeddings = None

        if "classical" in models:
            assert raw_plus_time is not None and engineered is not None
            for name, estimator, feature_name, features in _classical_specs(raw_plus_time, engineered):
                print(f"\n=== {name} | seed {run_seed} | time-series CV ===")
                for fold in folds:
                    result = run_classical_model(
                        model_name=estimator,
                        feature_name=feature_name,
                        features=features,
                        y=graph.y,
                        time_step=graph.time_step,
                        split=fold.split,
                        output_dir=seed_dir,
                        seed=run_seed,
                        evaluate_test=False,
                        save_artifact=False,
                    )
                    val_records[name][run_seed]["pr_auc"].append(result["val_pr_auc"])
                    val_records[name][run_seed]["f1"].append(result["val_f1"])
                    print(
                        f"  {fold.name} val PR-AUC={result['val_pr_auc']:.4f} "
                        f"F1={result['val_f1']:.4f}"
                    )
                print(f"=== {name} | seed {run_seed} | final test ===")
                result = run_classical_model(
                    model_name=estimator,
                    feature_name=feature_name,
                    features=features,
                    y=graph.y,
                    time_step=graph.time_step,
                    split=final_split,
                    output_dir=seed_dir,
                    seed=run_seed,
                )
                for row in result["rows"]:
                    test_rows.append({"seed": run_seed, "model": name, **row})
                    for key in (
                        "pr_auc",
                        "f1",
                        "precision_at_fixed_recall",
                        "f1_at_fixed_recall",
                        "threshold_at_fixed_recall",
                    ):
                        test_records[name][str(row["horizon"])][key].append(float(row[key]))
                print(
                    f"Validation PR-AUC: {result['val_pr_auc']:.4f} | "
                    f"F1 threshold: {result['threshold']:.4f}"
                )

        if "node2vec" in models:
            print(f"\n=== node2vec_logistic | seed {run_seed} ===")
            from src.models.node2vec import learn_embeddings, run_node2vec

            n2v_device = _select_torch_device(allow_mps=False)
            print(f"Used device for Node2Vec: {n2v_device}")
            node2vec_embeddings = learn_embeddings(
                graph.edge_index,
                graph.num_nodes,
                device=n2v_device,
                seed=run_seed,
                time_step=graph.time_step,
                epochs=node2vec_epochs,
            )
            name = "node2vec_logistic"
            for fold in folds:
                result = run_node2vec(
                    edge_index=graph.edge_index,
                    num_nodes=graph.num_nodes,
                    y=graph.y,
                    time_step=graph.time_step,
                    split=fold.split,
                    output_dir=seed_dir,
                    device=n2v_device,
                    seed=run_seed,
                    embeddings=node2vec_embeddings,
                    evaluate_test=False,
                    save_artifact=False,
                )
                val_records[name][run_seed]["pr_auc"].append(result["val_pr_auc"])
                val_records[name][run_seed]["f1"].append(result["val_f1"])
                print(
                    f"  {fold.name} val PR-AUC={result['val_pr_auc']:.4f} "
                    f"F1={result['val_f1']:.4f}"
                )
            result = run_node2vec(
                edge_index=graph.edge_index,
                num_nodes=graph.num_nodes,
                y=graph.y,
                time_step=graph.time_step,
                split=final_split,
                output_dir=seed_dir,
                device=n2v_device,
                seed=run_seed,
                embeddings=node2vec_embeddings,
            )
            for row in result["rows"]:
                test_rows.append({"seed": run_seed, "model": name, **row})
                for key in (
                    "pr_auc",
                    "f1",
                    "precision_at_fixed_recall",
                    "f1_at_fixed_recall",
                    "threshold_at_fixed_recall",
                ):
                    test_records[name][str(row["horizon"])][key].append(float(row[key]))
            print(
                f"Validation PR-AUC: {result['val_pr_auc']:.4f} | "
                f"F1 threshold: {result['threshold']:.4f}"
            )

        if "graphsage" in models:
            print(f"\n=== graphsage | seed {run_seed} ===")
            from src.models.graphsage import run_graphsage

            sage_device = _select_torch_device(allow_mps=True)
            print(f"Used device for GraphSAGE: {sage_device}")
            name = "graphsage"
            for fold in folds:
                fold_x, _ = fit_training_scaler(graph.x, fold.split.early_train)
                result = run_graphsage(
                    validation_x=fold_x,
                    final_x=fold_x,
                    edge_index=graph.edge_index,
                    y=graph.y,
                    time_step=graph.time_step,
                    split=fold.split,
                    output_dir=seed_dir,
                    device=sage_device,
                    seed=run_seed,
                    epochs=graphsage_epochs,
                    evaluate_test=False,
                    save_artifact=False,
                )
                val_records[name][run_seed]["pr_auc"].append(result["val_pr_auc"])
                val_records[name][run_seed]["f1"].append(result["val_f1"])
                print(
                    f"  {fold.name} val PR-AUC={result['val_pr_auc']:.4f} "
                    f"F1={result['val_f1']:.4f} | best epoch={result['best_epoch']}"
                )
            early_x, _ = fit_training_scaler(graph.x, final_split.early_train)
            final_x, _ = fit_training_scaler(graph.x, final_split.final_train)
            result = run_graphsage(
                validation_x=early_x,
                final_x=final_x,
                edge_index=graph.edge_index,
                y=graph.y,
                time_step=graph.time_step,
                split=final_split,
                output_dir=seed_dir,
                device=sage_device,
                seed=run_seed,
                epochs=graphsage_epochs,
            )
            for row in result["rows"]:
                test_rows.append({"seed": run_seed, "model": name, **row})
                for key in (
                    "pr_auc",
                    "f1",
                    "precision_at_fixed_recall",
                    "f1_at_fixed_recall",
                    "threshold_at_fixed_recall",
                ):
                    test_records[name][str(row["horizon"])][key].append(float(row[key]))
            print(
                f"Validation PR-AUC: {result['val_pr_auc']:.4f} | "
                f"best epoch: {result['best_epoch']}"
            )

        seed_classical = [
            float(np.mean(val_records[name][run_seed]["pr_auc"]))
            for name in val_records
            if name.startswith(("random_forest", "xgboost")) and run_seed in val_records[name]
        ]
        if seed_classical:
            classical_val_means.append(max(seed_classical))
        if "graphsage" in val_records and run_seed in val_records["graphsage"]:
            graphsage_val_means.append(float(np.mean(val_records["graphsage"][run_seed]["pr_auc"])))

    model_summaries: dict[str, dict] = {}
    for name, by_seed in val_records.items():
        seed_pr = [float(np.mean(vals["pr_auc"])) for vals in by_seed.values()]
        seed_f1 = [float(np.mean(vals["f1"])) for vals in by_seed.values()]
        horizons = {
            horizon: {metric: _mean_std(values) for metric, values in metrics.items()}
            for horizon, metrics in test_records.get(name, {}).items()
        }
        model_summaries[name] = {
            "validation_pr_auc": _mean_std(seed_pr),
            "validation_f1": _mean_std(seed_f1),
            "test_by_horizon": horizons,
            "folds_by_seed": {
                str(seed_i): {
                    "pr_auc": records["pr_auc"],
                    "f1": records["f1"],
                }
                for seed_i, records in by_seed.items()
            },
        }

    fallback_triggered = bool(
        graphsage_val_means
        and classical_val_means
        and float(np.mean(graphsage_val_means)) < float(np.mean(classical_val_means))
    )
    summary = {
        "seeds": list(run_seeds),
        "target_recall": TARGET_RECALL,
        "calibration": {
            "method": "isotonic",
            "fallback": "sigmoid",
            "fit_on": "validation set only (CalibratedClassifierCV, cv='prefit')",
        },
        "causal_topology": {
            "graphsage": "A node at time T aggregates only from neighbors with time <= T.",
            "node2vec": "Random walks may only move to the same or an earlier time step.",
        },
        "cross_validation": {
            "scheme": "expanding_window",
            "folds": [
                {
                    "name": name,
                    "train_steps": [1, train_end],
                    "validation_steps": [val_start, val_end],
                }
                for name, train_end, val_start, val_end in EXPANDING_WINDOW_SPECS
            ],
            "final_train_steps": [1, 34],
            "test_steps": [35, 49],
            "horizons": {"1-5": [35, 39], "6-10": [40, 44], "11-15": [45, 49]},
        },
        "confidence_intervals": model_summaries,
        "graphsage_fallback_triggered": fallback_triggered,
        "fallback_rule": (
            "Trigger when mean GraphSAGE validation PR-AUC across seeds is below "
            "the best mean classical ML validation PR-AUC."
        ),
        "heterophily_note": HETEROPHILY_NOTE,
        "class_counts": {
            "illicit": int(np.sum(graph.y == 1)),
            "licit": int(np.sum(graph.y == 0)),
            "unknown": int(np.sum(graph.y == 2)),
        },
    }

    metrics_csv = report_dir / "metrics_by_horizon.csv"
    metrics_df = pd.DataFrame(test_rows)
    metrics_df.to_csv(metrics_csv, index=False)
    (report_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Test results (PR-AUC is primary; mean ± std across seeds) ===")
    if model_summaries:
        for name, block in model_summaries.items():
            print(f"\n{name}")
            val_pr = block["validation_pr_auc"]
            val_f1 = block["validation_f1"]
            print(
                f"  CV PR-AUC {val_pr['mean']:.4f} ± {val_pr['std']:.4f} | "
                f"CV F1 {val_f1['mean']:.4f} ± {val_f1['std']:.4f}"
            )
            for horizon, metrics in block["test_by_horizon"].items():
                pr = metrics["pr_auc"]
                f1 = metrics["f1"]
                prec90 = metrics["precision_at_fixed_recall"]
                print(
                    f"  {horizon}: PR-AUC {pr['mean']:.4f} ± {pr['std']:.4f} | "
                    f"F1 {f1['mean']:.4f} ± {f1['std']:.4f} | "
                    f"P@{TARGET_RECALL:.0%} recall {prec90['mean']:.4f} ± {prec90['std']:.4f}"
                )
    if not metrics_df.empty:
        print("\nPer-seed horizon table:")
        print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved reports to: {report_dir}")
    if fallback_triggered:
        print("FALLBACK: GraphSAGE validation PR-AUC is below the best classical ML baseline.")
    print(f"\n{HETEROPHILY_NOTE}")
    return metrics_csv
