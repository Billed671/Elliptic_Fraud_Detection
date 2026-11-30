"""Node2Vec structural embedding baseline with causal random walks."""

from __future__ import annotations

from pathlib import Path

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import coalesce

from src.metrics import calibrate_estimator, choose_f1_threshold, evaluate_by_horizon
from src.splits import TemporalSplit


def causal_walk_edge_index(edge_index: np.ndarray, time_step: np.ndarray) -> np.ndarray:
    """Directed walk graph that never steps into a strictly later time.

    Each original edge is considered in both directions; a hop ``u -> v`` is
    kept only when ``time[v] <= time[u]``. Walks may therefore move backward
    in time or stay inside the same step, but never into the future.
    """
    src = np.concatenate([edge_index[0], edge_index[1]]).astype(np.int64, copy=False)
    dst = np.concatenate([edge_index[1], edge_index[0]]).astype(np.int64, copy=False)
    time_step = np.asarray(time_step)
    keep = time_step[dst] <= time_step[src]
    not_self = src != dst
    keep = keep & not_self
    if not np.any(keep):
        return np.empty((2, 0), dtype=np.int64)
    return np.stack([src[keep], dst[keep]], axis=0)


def learn_embeddings(
    edge_index: np.ndarray,
    num_nodes: int,
    *,
    device: torch.device,
    seed: int,
    time_step: np.ndarray | None = None,
    embedding_dim: int = 64,
    epochs: int = 5,
) -> np.ndarray:
    """Learn unsupervised Node2Vec embeddings on the causal walk graph."""
    try:
        from torch_geometric.nn import Node2Vec
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Node2Vec requires torch-geometric.") from exc
    torch.manual_seed(seed)
    walk_edges = edge_index
    if time_step is not None:
        walk_edges = causal_walk_edge_index(edge_index, time_step)
    edges = torch.as_tensor(walk_edges, dtype=torch.long)
    edges = coalesce(edges, num_nodes=num_nodes)
    model = Node2Vec(
        edges,
        embedding_dim=embedding_dim,
        walk_length=20,
        context_size=10,
        walks_per_node=5,
        num_negative_samples=1,
        p=1.0,
        q=1.0,
        sparse=True,
        num_nodes=num_nodes,
    ).to(device)

    try:
        loader = model.loader(batch_size=256, shuffle=True, num_workers=0)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for positive_rw, negative_rw in loader:
                optimizer.zero_grad()
                loss = model.loss(positive_rw.to(device), negative_rw.to(device))
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            if not losses:
                raise RuntimeError("Node2Vec generated no random walks.")
            print(f"Node2Vec epoch {epoch}/{epochs} - loss={np.mean(losses):.4f}")
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Node2Vec random-walk sampling needs a compatible PyG extension "
            "(pyg-lib or torch-cluster). Install the extension matching your "
            "PyTorch/CUDA build; see https://pytorch-geometric.readthedocs.io/."
        ) from exc

    model.eval()
    with torch.no_grad():
        return model.embedding.weight.detach().cpu().numpy().astype(np.float32)


def run_node2vec(
    *,
    edge_index: np.ndarray,
    num_nodes: int,
    y: np.ndarray,
    time_step: np.ndarray,
    split: TemporalSplit,
    output_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int = 5,
    embeddings: np.ndarray | None = None,
    evaluate_test: bool = True,
    save_artifact: bool = True,
) -> dict:
    if embeddings is None:
        embeddings = learn_embeddings(
            edge_index,
            num_nodes,
            device=device,
            seed=seed,
            time_step=time_step,
            epochs=epochs,
        )
    validation_scaler = StandardScaler().fit(embeddings[split.early_train])
    validation_embeddings = validation_scaler.transform(embeddings).astype(np.float32)
    validation_model = LogisticRegression(
        max_iter=1000, class_weight="balanced", C=1.0, random_state=seed
    )
    val_truth = (y[split.validation] == 1).astype(int)
    validation_model.fit(validation_embeddings[split.early_train], (y[split.early_train] == 1).astype(int))
    calibrated_val = calibrate_estimator(
        validation_model, validation_embeddings[split.validation], val_truth
    )
    val_prob = calibrated_val.predict_proba(validation_embeddings[split.validation])[:, 1]
    threshold = choose_f1_threshold(val_truth, val_prob)
    val_pr_auc = float(average_precision_score(val_truth, val_prob))
    val_f1 = float(f1_score(val_truth, (val_prob >= threshold).astype(int), zero_division=0))

    rows: list[dict] = []
    if evaluate_test:
        final_scaler = StandardScaler().fit(embeddings[split.final_train])
        final_embeddings = final_scaler.transform(embeddings).astype(np.float32)
        final_model = LogisticRegression(
            max_iter=1000, class_weight="balanced", C=1.0, random_state=seed
        )
        final_model.fit(final_embeddings[split.final_train], (y[split.final_train] == 1).astype(int))
        calibrated = calibrate_estimator(
            final_model, final_embeddings[split.validation], val_truth
        )
        test_prob = calibrated.predict_proba(final_embeddings)[:, 1]
        rows = evaluate_by_horizon(y, test_prob, time_step, threshold)
        if save_artifact:
            output_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": calibrated,
                    "scaler": final_scaler,
                    "threshold": threshold,
                    "embedding_dim": embeddings.shape[1],
                    "causal_walks": True,
                },
                output_dir / "node2vec_logistic.joblib",
            )
            np.save(output_dir / "node2vec_embeddings.npy", embeddings)

    return {
        "rows": rows,
        "val_pr_auc": val_pr_auc,
        "val_f1": val_f1,
        "threshold": threshold,
    }
