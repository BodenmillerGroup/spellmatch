"""Dense reference implementations of the product graph (manuscript notation).

For cell pairs v = (a, x) and w = (b, y), indexed as a * n2 + x (row-major).
"""

import numpy as np

from spellmatch.sparse_graph import SparseGraph


def dense_adj(graph1: SparseGraph, graph2: SparseGraph) -> np.ndarray:
    """Product graph adjacency A = A1 ⊗ A2."""
    return np.kron(graph1.adj.toarray(), graph2.adj.toarray()).astype(np.float64)


def dense_distance_cdist(
    graph1: SparseGraph, graph2: SparseGraph, distance_cdiff_thres: float
) -> np.ndarray:
    """Distance cross-distance term M = A ⊙ D_distance (Eq. 15)."""
    n1, n2 = len(graph1), len(graph2)
    dists1 = graph1.dists.toarray().astype(np.float64)
    dists2 = graph2.dists.toarray().astype(np.float64)
    # Y[(a, x), (b, y)] = ((E1(a, b) - E2(x, y)) / θ)^2
    y = (dists1[:, None, :, None] - dists2[None, :, None, :]) / distance_cdiff_thres
    y = np.square(y).reshape(n1 * n2, n1 * n2)
    return dense_adj(graph1, graph2) * np.minimum(y, 1)


def dense_w_tilde(
    adj: np.ndarray,
    cell_pair_cdists: list[tuple[float, np.ndarray]],
    distance_weight: float,
    distance_cdist: np.ndarray | None,
) -> np.ndarray:
    """Normalized cell pair similarity matrix W~ = D^(-1/2) W D^(-1/2) (Eqs. 1-2).

    Without cross-distances (topology only), W = A.
    """
    total_weight = 2 * sum(weight for weight, _ in cell_pair_cdists) + distance_weight
    c = np.zeros(len(adj))
    for weight, cdist in cell_pair_cdists:
        c += weight * cdist.ravel().astype(np.float64)
    pairwise_cdist = c[:, None] + c[None, :]
    if distance_weight > 0:
        pairwise_cdist = pairwise_cdist + distance_weight * distance_cdist
    w = adj
    if total_weight > 0:
        w = adj * (1 - pairwise_cdist / total_weight)
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.zeros_like(deg)
    deg_inv_sqrt[deg > 0] = deg[deg > 0] ** -0.5
    return deg_inv_sqrt[:, None] * w * deg_inv_sqrt[None, :]
