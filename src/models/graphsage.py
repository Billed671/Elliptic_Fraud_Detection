"""Two-layer GraphSAGE baseline with causal (future-masked) message passing."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score
from torch import nn
from torch_geometric.nn import SAGEConv

from src.metrics import (
    apply_calibrator,
    choose_f1_threshold,
    evaluate_by_horizon,
    fit_probability_calibrator,
)
from src.splits import TemporalSplit


def causal_message_passing_edge_index(
    edge_index: torch.Tensor, node_time: torch.Tensor
) -> torch.Tensor:
    """Keep edges whose source is at the same or an earlier time than the destination.

    SAGEConv aggregates from ``edge_index[0]`` (source) into ``edge_index[1]``
    (target), so a node at time T only receives messages from neighbors with
    time <= T.
    """
    src, dst = edge_index[0], edge_index[1]
    keep = node_time[src] <= node_time[dst]
    if bool(keep.all()):
        return edge_index
    return edge_index[:, keep]


class GraphSAGE(nn.Module):
    """Two-layer node classifier with a scalar illicit-class logit."""

    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 1)
        self.dropout = dropout

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, node_time: torch.Tensor
    ) -> torch.Tensor:
        causal_edges = causal_message_passing_edge_index(edge_index, node_time)
        x = self.conv1(x, causal_edges).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, causal_edges).squeeze(-1)


def _predict_probabilities(
    model: GraphSAGE,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    node_time: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device), edge_index.to(device), node_time.to(device))
        return torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)


def _fit_graphsage(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    node_time: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    validation_idx: np.ndarray | None = None,
) -> tuple[GraphSAGE, int, float | None]:
    torch.manual_seed(seed)
    model = GraphSAGE(x.shape[1]).to(device)
    x_device, edge_device, time_device, y_device = (
        x.to(device),
        edge_index.to(device),
        node_time.to(device),
        y.to(device),
    )
    train_tensor = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    train_labels = y_device[train_tensor]
    positives = torch.clamp(train_labels.sum(), min=1)
    negatives = torch.clamp((1 - train_labels).sum(), min=1)
    pos_weight = (negatives / positives).to(torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_score = -float("inf")
    best_epoch = epochs
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_device, edge_device, time_device)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_tensor], train_labels.float(), pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()

        if validation_idx is not None:
            model.eval()
            with torch.no_grad():
                val_tensor = torch.as_tensor(validation_idx, dtype=torch.long, device=device)
                probabilities = torch.sigmoid(
                    model(x_device, edge_device, time_device)[val_tensor]
                ).cpu().numpy()
            truth = (y[validation_idx].cpu().numpy() == 1).astype(int)
            score = float(average_precision_score(truth, probabilities))
            print(f"GraphSAGE epoch {epoch}/{epochs} - loss={loss.item():.4f} - val PR-AUC={score:.4f}")
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            print(f"GraphSAGE epoch {epoch}/{epochs} - loss={loss.item():.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, (None if validation_idx is None else best_score)


def run_graphsage(
    *,
    validation_x: np.ndarray,
    final_x: np.ndarray,
    edge_index: np.ndarray,
    y: np.ndarray,
    time_step: np.ndarray,
    split: TemporalSplit,
    output_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int = 20,
    evaluate_test: bool = True,
    save_artifact: bool = True,
) -> dict:
    """Train with causal topology, calibrate on validation, optionally score test."""
    validation_tensor = torch.as_tensor(validation_x, dtype=torch.float32)
    final_tensor = torch.as_tensor(final_x, dtype=torch.float32)
    edge_tensor = torch.as_tensor(edge_index, dtype=torch.long)
    time_tensor = torch.as_tensor(time_step, dtype=torch.long)
    y_tensor = torch.as_tensor((y == 1).astype(np.float32))
    val_truth = (y[split.validation] == 1).astype(int)

    validation_model, best_epoch, _ = _fit_graphsage(
        validation_tensor,
        edge_tensor,
        time_tensor,
        y_tensor,
        split.early_train,
        device=device,
        seed=seed,
        epochs=epochs,
        validation_idx=split.validation,
    )
    val_raw = _predict_probabilities(
        validation_model, validation_tensor, edge_tensor, time_tensor, device
    )[split.validation]
    calibrator = fit_probability_calibrator(val_raw, val_truth)
    val_prob = apply_calibrator(calibrator, val_raw)
    threshold = choose_f1_threshold(val_truth, val_prob)
    val_pr_auc = float(average_precision_score(val_truth, val_prob))
    val_f1 = float(f1_score(val_truth, (val_prob >= threshold).astype(int), zero_division=0))

    rows: list[dict] = []
    if evaluate_test:
        final_model, _, _ = _fit_graphsage(
            final_tensor,
            edge_tensor,
            time_tensor,
            y_tensor,
            split.final_train,
            device=device,
            seed=seed,
            epochs=best_epoch,
        )
        raw_all = _predict_probabilities(
            final_model, final_tensor, edge_tensor, time_tensor, device
        )
        calibrator = fit_probability_calibrator(raw_all[split.validation], val_truth)
        test_prob = apply_calibrator(calibrator, raw_all)
        rows = evaluate_by_horizon(y, test_prob, time_step, threshold)
        if save_artifact:
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": final_model.state_dict(),
                    "input_dim": final_x.shape[1],
                    "hidden_dim": 64,
                    "threshold": threshold,
                    "epochs": best_epoch,
                    "causal_topology": True,
                },
                output_dir / "graphsage.pt",
            )
            joblib.dump(calibrator, output_dir / "graphsage_calibrator.joblib")

    return {
        "rows": rows,
        "val_pr_auc": val_pr_auc,
        "val_f1": val_f1,
        "threshold": threshold,
        "best_epoch": best_epoch,
    }
