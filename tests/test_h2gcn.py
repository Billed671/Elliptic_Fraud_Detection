from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.h2gcn import assert_sparse_adj_budget, run_h2gcn
from src.splits import make_temporal_split


def _tiny_graph():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(12, 8)).astype(np.float32)
    time_step = np.array([1, 1, 1, 29, 29, 30, 31, 34, 35, 40, 45, 49], dtype=np.int64)
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    edge_index = np.array(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]],
        dtype=np.int64,
    )
    split = make_temporal_split(y, time_step)
    return x, edge_index, y, time_step, split


def test_run_h2gcn_smoke(tmp_path: Path):
    x, edge_index, y, time_step, split = _tiny_graph()
    rows, val_score, threshold, best_epoch, history = run_h2gcn(
        validation_x=x,
        final_x=x,
        edge_index=edge_index,
        y=y,
        time_step=time_step,
        split=split,
        output_dir=tmp_path,
        device=torch.device("cpu"),
        seed=42,
        epochs=2,
    )
    assert isinstance(val_score, float)
    assert np.isfinite(val_score)
    assert 0.0 <= threshold <= 1.0
    assert best_epoch in (1, 2)
    assert set(history) == {"x", "train_loss", "val_pr_auc"}
    assert len(history["x"]) == len(history["train_loss"]) == len(history["val_pr_auc"]) == 2
    assert len(rows) == 4
    assert (tmp_path / "h2gcn.pt").is_file()


def test_dense_adjacency_guard_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("src.models.h2gcn.available_memory_bytes", lambda device: 1)
    with pytest.raises(RuntimeError, match="dense"):
        assert_sparse_adj_budget(10_000, torch.device("cpu"))
