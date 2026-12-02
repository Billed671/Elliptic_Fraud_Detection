"""H2GCN baseline for heterophilous node classification on Elliptic.

H2GCN uses the same transductive full-graph view as GraphSAGE: the complete
observed topology is visible during message passing, but test labels never
enter the loss or metric computation. It is added specifically because Elliptic
is heterophilous (illicit transactions often sit next to licit neighbors),
where ego-neighbor separation and higher-order neighborhoods help more than
plain neighborhood smoothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.utils import degree, remove_self_loops

from src.metrics import choose_f1_threshold, evaluate_by_horizon
from src.splits import TemporalSplit
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

def _empty_history() -> dict[str, list[float | int]]:
    return {"x": [], "train_loss": [], "val_pr_auc": []}


def available_memory_bytes(device: torch.device) -> int:
    """Best-effort free-memory estimate for the dense-adjacency guard."""
    if device.type == "cuda" and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info(device)
        return int(free)
    try:
        import os

        page = os.sysconf("SC_PAGE_SIZE")
        avail = os.sysconf("SC_AVPHYS_PAGES")
        return int(page * avail)
    except (ValueError, OSError, AttributeError):
        return 8 * 1024**3


def estimate_coo_bytes(nnz: int, dtype: torch.dtype = torch.float32) -> int:
    """Approximate RAM of a COO sparse tensor: two int64 index rows + values."""
    return int(nnz) * (2 * 8 + torch.empty((), dtype=dtype).element_size())


def two_hop_nnz_upper_bound(edge_index: torch.Tensor, num_nodes: int) -> int:
    """nnz(Â @ Â) <= sum over middle nodes k of out_deg(k) * in_deg(k)."""
    src, dst = edge_index[0], edge_index[1]
    out_deg = degree(src, num_nodes=num_nodes, dtype=torch.float64)
    in_deg = degree(dst, num_nodes=num_nodes, dtype=torch.float64)
    return int((out_deg * in_deg).sum().item())


def assert_sparse_adj_budget(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
    safety_factor: float = 3.0,
) -> None:
    """Raise only if the SPARSE 1-hop and 2-hop structures cannot fit in memory."""
    nnz1 = int(edge_index.shape[1])
    nnz2 = two_hop_nnz_upper_bound(edge_index, num_nodes)
    needed = safety_factor * (estimate_coo_bytes(nnz1, dtype) + estimate_coo_bytes(nnz2, dtype))
    budget = available_memory_bytes(device)
    if needed > budget:
        raise RuntimeError(
            f"H2GCN sparse adjacencies need ~{needed / 1024**3:.2f} GiB "
            f"(nnz1={nnz1:,}, nnz2<={nnz2:,}) but only {budget / 1024**3:.2f} GiB free."
        )


def _require_sparse(matrix: torch.Tensor, name: str) -> torch.Tensor:
    if not matrix.is_sparse:
        raise RuntimeError(
            f"{name} materialized as a dense tensor of shape {tuple(matrix.shape)}. "
            "H2GCN keeps adjacency powers sparse to stay within memory on Elliptic "
            "(~203k nodes)."
        )
    return matrix


def build_normalized_sparse_powers(
    edge_index: torch.Tensor, num_nodes: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric-normalized 1-hop and 2-hop adjacency, both sparse, no self-loops.

    Â = D^{-1/2} A D^{-1/2} with A the (directed) graph without self-loops.
    The 2-hop operator is the sparse product Â @ Â, never a dense n×n matrix.
    """
    assert_sparse_adj_budget(edge_index, num_nodes, device)  # sparse budget, NOT dense
    edge_index = edge_index.to(device)
    edge_index, _ = remove_self_loops(edge_index)
    # A[dst, src] so (A @ X)[dst] aggregates from sources (neighbors) into dst.
    row, col = edge_index[1], edge_index[0]
    deg = degree(row, num_nodes=num_nodes, dtype=torch.float32)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt = torch.nan_to_num(deg_inv_sqrt, nan=0.0, posinf=0.0, neginf=0.0)
    values = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    indices = torch.stack([row, col], dim=0)
    adj = torch.sparse_coo_tensor(
        indices, values, (num_nodes, num_nodes), device=device, dtype=torch.float32
    ).coalesce()
    _require_sparse(adj, "1-hop adjacency")
    adj2 = torch.sparse.mm(adj, adj)
    _require_sparse(adj2, "2-hop adjacency (sparse product Â@Â)")
    return adj, adj2.coalesce()


def _try_pyg_h2gcn(in_channels: int, hidden_channels: int, dropout: float):
    try:
        from torch_geometric.nn.models import H2GCN as PyGH2GCN
    except ImportError:
        return None
    kwargs_options = (
        dict(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=1,
            num_layers=2,
            dropout=dropout,
        ),
        dict(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=1,
            dropout=dropout,
        ),
    )
    for kwargs in kwargs_options:
        try:
            return PyGH2GCN(**kwargs)
        except TypeError:
            continue
    return None


class ManualH2GCN(nn.Module):
    """Zhu et al. 2020 H2GCN with ego-neighbor separation and hop concatenation."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        dropout: float = 0.3,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.embed = nn.Linear(in_channels, hidden_channels)
        concat_dim = hidden_channels * (2 ** (num_layers + 1) - 1)
        self.classifier = nn.Linear(concat_dim, 1)

    def forward(
        self, x: torch.Tensor, adj_1hop: torch.Tensor, adj_2hop: torch.Tensor
    ) -> torch.Tensor:
        # (a) ego embedding is kept separate from neighborhood aggregation.
        h = self.embed(x).relu()
        representations = [h]
        current = h
        for _ in range(self.num_layers):
            # (b) 1-hop and 2-hop messages; aggregators have no self-loops.
            hop1 = torch.sparse.mm(adj_1hop, current)
            hop2 = torch.sparse.mm(adj_2hop, current)
            current = torch.cat([hop1, hop2], dim=-1)
            representations.append(current)
        # (c) concatenate intermediate representations before the classifier.
        combined = torch.cat(representations, dim=-1)
        combined = F.dropout(combined, p=self.dropout, training=self.training)
        return self.classifier(combined).squeeze(-1)


class H2GCN(nn.Module):
    """Binary H2GCN wrapper: PyG built-in when present, otherwise ManualH2GCN."""

    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        pyg_model = _try_pyg_h2gcn(in_channels, hidden_channels, dropout)
        self.hidden_channels = hidden_channels
        if pyg_model is not None:
            self.backend = "pyg"
            self.pyg_model = pyg_model
            self.manual = None
            print("Using PyG built-in H2GCN.")
        else:
            self.backend = "manual"
            self.pyg_model = None
            self.manual = ManualH2GCN(in_channels, hidden_channels=hidden_channels, dropout=dropout)
            print("PyG H2GCN is unavailable; using the sparse Zhu et al. 2020 implementation.")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        adj_1hop: torch.Tensor | None = None,
        adj_2hop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.backend == "pyg":
            assert self.pyg_model is not None
            out = self.pyg_model(x, edge_index)
            return out.squeeze(-1)
        assert self.manual is not None and adj_1hop is not None and adj_2hop is not None
        return self.manual(x, adj_1hop, adj_2hop)


def _select_h2gcn_device(device: torch.device) -> torch.device:
    if device.type == "mps":
        print("H2GCN sparse products are not reliable on MPS; using CPU.")
        return torch.device("cpu")
    return device


def _fit_h2gcn(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    adj_1hop: torch.Tensor,
    adj_2hop: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    epochs: int,
    validation_idx: np.ndarray | None = None,
) -> tuple[H2GCN, int, float | None, dict[str, list[float | int]]]:
    torch.manual_seed(seed)
    model = H2GCN(x.shape[1]).to(device)
    x_device = x.to(device)
    edge_device = edge_index.to(device)
    y_device = y.to(device)
    train_tensor = torch.as_tensor(train_idx, dtype=torch.long, device=device)
    train_labels = y_device[train_tensor]
    positives = torch.clamp(train_labels.sum(), min=1)
    negatives = torch.clamp((1 - train_labels).sum(), min=1)
    pos_weight = (negatives / positives).to(torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    history = _empty_history()

    best_score = -float("inf")
    best_epoch = epochs
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_device, edge_device, adj_1hop, adj_2hop)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_tensor], train_labels.float(), pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()
        history["x"].append(epoch)
        history["train_loss"].append(float(loss.item()))

        if validation_idx is not None:
            model.eval()
            with torch.no_grad():
                val_tensor = torch.as_tensor(validation_idx, dtype=torch.long, device=device)
                probabilities = torch.sigmoid(
                    model(x_device, edge_device, adj_1hop, adj_2hop)[val_tensor]
                ).cpu().numpy()
            truth = (y[validation_idx].detach().cpu().numpy() == 1).astype(int)
            score = float(average_precision_score(truth, probabilities))
            history["val_pr_auc"].append(score)
            print(f"H2GCN epoch {epoch}/{epochs} - loss={loss.item():.4f} - val PR-AUC={score:.4f}")
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            history["val_pr_auc"].append(float("nan"))
            print(f"H2GCN epoch {epoch}/{epochs} - loss={loss.item():.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, (None if validation_idx is None else best_score), history


def run_h2gcn(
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
) -> tuple[list[dict], float, float, int, dict[str, list[float | int]]]:
    """Validate on steps 30-34, then refit on all known labels in steps 1-34."""
    device = _select_h2gcn_device(device)
    validation_tensor = torch.as_tensor(validation_x, dtype=torch.float32)
    final_tensor = torch.as_tensor(final_x, dtype=torch.float32)
    edge_tensor = torch.as_tensor(edge_index, dtype=torch.long)
    y_tensor = torch.as_tensor((y == 1).astype(np.float32))
    adj_1hop, adj_2hop = build_normalized_sparse_powers(edge_tensor, validation_x.shape[0], device)

    validation_model, best_epoch, val_score, history = _fit_h2gcn(
        validation_tensor,
        edge_tensor,
        adj_1hop,
        adj_2hop,
        y_tensor,
        split.early_train,
        device=device,
        seed=seed,
        epochs=epochs,
        validation_idx=split.validation,
    )
    if val_score is None:
        raise RuntimeError("H2GCN validation score was not produced.")
    validation_model.eval()
    with torch.no_grad():
        val_tensor = torch.as_tensor(split.validation, dtype=torch.long, device=device)
        val_logits = validation_model(
            validation_tensor.to(device), edge_tensor.to(device), adj_1hop, adj_2hop
        )
        val_prob = torch.sigmoid(val_logits[val_tensor]).cpu().numpy()
    threshold = choose_f1_threshold((y[split.validation] == 1).astype(int), val_prob)

    final_model, _, _, _ = _fit_h2gcn(
        final_tensor,
        edge_tensor,
        adj_1hop,
        adj_2hop,
        y_tensor,
        split.final_train,
        device=device,
        seed=seed,
        epochs=best_epoch,
    )
    final_model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(
            final_model(final_tensor.to(device), edge_tensor.to(device), adj_1hop, adj_2hop)
        )
        test_prob = probabilities.cpu().numpy()
    rows = evaluate_by_horizon(y, test_prob, time_step, threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "input_dim": final_x.shape[1],
            "hidden_dim": 64,
            "threshold": threshold,
            "epochs": best_epoch,
            "backend": final_model.backend,
        },
        output_dir / "h2gcn.pt",
    )
    return rows, val_score, threshold, best_epoch, history
