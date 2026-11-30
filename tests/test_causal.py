import numpy as np
import torch

from src.models.graphsage import GraphSAGE, causal_message_passing_edge_index
from src.models.node2vec import causal_walk_edge_index


def test_graphsage_masks_future_neighbors():
    # 0(t=1) -> 1(t=2) is allowed for aggregation into node 1.
    # 1(t=2) -> 0(t=1) would leak the future into node 0 and must be dropped.
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    node_time = torch.tensor([1, 2], dtype=torch.long)
    causal = causal_message_passing_edge_index(edge_index, node_time)
    assert causal.shape == (2, 1)
    assert causal.tolist() == [[0], [1]]


def test_graphsage_forward_uses_causal_edges():
    torch.manual_seed(0)
    model = GraphSAGE(in_channels=2, hidden_channels=4, dropout=0.0)
    model.eval()
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    edge_index = torch.tensor([[0, 2], [2, 0]], dtype=torch.long)
    node_time = torch.tensor([1, 2, 3], dtype=torch.long)
    with torch.no_grad():
        out = model(x, edge_index, node_time)
    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_node2vec_walks_never_enter_the_future():
    edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64)
    time_step = np.array([1, 3])
    walks = causal_walk_edge_index(edge_index, time_step)
    assert walks.shape[0] == 2
    src, dst = walks
    assert np.all(time_step[dst] <= time_step[src])
    assert np.all(dst == 0) and np.all(src == 1)


def test_node2vec_allows_same_step_and_backward_hops():
    edge_index = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64)
    time_step = np.array([5, 5, 4])
    walks = causal_walk_edge_index(edge_index, time_step)
    src, dst = walks
    assert np.all(time_step[dst] <= time_step[src])
    pairs = set(zip(src.tolist(), dst.tolist(), strict=False))
    assert (0, 1) in pairs
    assert (1, 0) in pairs
    assert (0, 2) in pairs
    assert (1, 2) in pairs
    assert (2, 1) not in pairs
    assert (2, 0) not in pairs
