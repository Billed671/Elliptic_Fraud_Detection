"""Headless training-curve and confidence-interval figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED_COLORS = {42: "#1f77b4", 123: "#ff7f0e", 456: "#2ca02c"}
SEED_JITTER = {42: -0.12, 123: 0.0, 456: 0.12}

BOXPLOT_MODEL_ORDER = (
    "random_forest_raw",
    "random_forest_engineered",
    "xgboost_raw",
    "xgboost_engineered",
    "node2vec_logistic",
    "graphsage",
    "h2gcn",
)


def plot_model_curves(
    model_name: str,
    histories: dict[int, dict[str, list[float | int]]],
    x_label: str,
    out_path: str | Path,
) -> Path:
    """One figure per model: solid train loss and dashed val PR-AUC, colored by seed."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax_loss = plt.subplots(figsize=(8.5, 5.0))
    ax_prauc = ax_loss.twinx()

    for seed, history in sorted(histories.items(), key=lambda item: item[0]):
        color = SEED_COLORS.get(int(seed), "#333333")
        xs = list(history["x"])
        ax_loss.plot(
            xs,
            list(history["train_loss"]),
            color=color,
            linestyle="-",
            linewidth=1.8,
            label=f"seed {seed} loss",
        )
        ax_prauc.plot(
            xs,
            list(history["val_pr_auc"]),
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=f"seed {seed} PR-AUC",
        )

    ax_loss.set_xlabel(x_label)
    ax_loss.set_ylabel("training loss")
    ax_prauc.set_ylabel("validation PR-AUC")
    ax_prauc.set_ylim(0.0, 1.0)
    ax_loss.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax_loss.set_title(f"{model_name}: training loss and validation PR-AUC")
    handles_loss, labels_loss = ax_loss.get_legend_handles_labels()
    handles_pr, labels_pr = ax_prauc.get_legend_handles_labels()
    ax_loss.legend(handles_loss + handles_pr, labels_loss + labels_pr, loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_confidence_boxplot(
    scores_by_model: dict[str, dict[int, float]],
    out_path: str | Path,
) -> Path:
    """One box per model of per-seed validation PR-AUC, with seed-colored points."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [name for name in BOXPLOT_MODEL_ORDER if name in scores_by_model]
    ordered.extend(name for name in scores_by_model if name not in ordered)
    if not ordered:
        raise ValueError("scores_by_model is empty; nothing to plot.")

    data = []
    for name in ordered:
        seed_scores = scores_by_model[name]
        data.append([float(seed_scores[seed]) for seed in sorted(seed_scores)])

    fig, ax = plt.subplots(figsize=(max(8.0, 1.6 * len(ordered)), 5.2))
    box_kwargs = {"showfliers": False, "medianprops": {"color": "black"}}
    try:
        ax.boxplot(data, tick_labels=ordered, **box_kwargs)
    except TypeError:
        ax.boxplot(data, labels=ordered, **box_kwargs)
    for index, name in enumerate(ordered, start=1):
        values = np.asarray(data[index - 1], dtype=np.float64)
        median = float(np.nanmedian(values))
        ax.annotate(
            f"{median:.3f}",
            (index, median),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            va="bottom",
            fontsize=8,
        )
        for seed, score in scores_by_model[name].items():
            jitter = SEED_JITTER.get(int(seed), 0.0)
            ax.scatter(
                index + jitter,
                float(score),
                color=SEED_COLORS.get(int(seed), "#333333"),
                zorder=3,
                s=36,
                edgecolors="black",
                linewidths=0.4,
                label=f"seed {seed}" if index == 1 else None,
            )
    ax.set_ylabel("validation PR-AUC")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Validation PR-AUC across seeds")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
