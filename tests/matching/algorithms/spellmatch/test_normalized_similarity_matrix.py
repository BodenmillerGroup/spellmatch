import numpy as np
import pytest
from _data import make_graph
from _dense import dense_adj, dense_distance_cdist, dense_w_tilde

from spellmatch.matching.algorithms.spellmatch._kronecker_product_graph import (
    KroneckerProductGraph,
)
from spellmatch.matching.algorithms.spellmatch._normalized_similarity_matrix import (
    NormalizedSimilarityMatrix,
)
from spellmatch.matching.algorithms.spellmatch._restricted_product_graph import (
    RestrictedProductGraph,
)

N1, N2 = 20, 25


@pytest.mark.parametrize("product_graph_type", ["restricted", "kronecker"])
@pytest.mark.parametrize(
    "degree_weight, intensity_weight, distance_weight",
    [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.2, 0.5, 0.3)],
)
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_matches_dense(
    product_graph_type, degree_weight, intensity_weight, distance_weight, precision
):
    # one isolated source cell: cell pairs with degree zero
    graph1 = make_graph(N1, seed=1, extent=150.0)
    graph2 = make_graph(N2, seed=2)
    assert (graph1.degrees == 0).any()
    rng = np.random.default_rng(0)
    adj = dense_adj(graph1, graph2)
    distance_cdist = dense_distance_cdist(graph1, graph2, 5.0)
    if product_graph_type == "restricted":
        # random candidate cell pairs
        cell_pairs = np.sort(rng.choice(N1 * N2, size=N1 * N2 // 2, replace=False))
        product_graph = RestrictedProductGraph.build(
            cell_pairs, graph1, graph2, precision, 5.0
        )
        cdist_shape = (len(cell_pairs),)
        ix = np.ix_(cell_pairs, cell_pairs)
        adj, distance_cdist = adj[ix], distance_cdist[ix]
    else:
        product_graph = KroneckerProductGraph.build(graph1, graph2, precision, 5.0)
        cdist_shape = (N1, N2)
    cell_pair_cdists = [
        (weight, rng.uniform(size=cdist_shape).astype(precision))
        for weight in (degree_weight, intensity_weight)
        if weight > 0
    ]
    w_tilde = NormalizedSimilarityMatrix(
        product_graph, cell_pair_cdists, distance_weight, precision
    )
    s = rng.uniform(size=len(adj)).astype(precision)
    result = w_tilde @ s
    expected = dense_w_tilde(
        adj, cell_pair_cdists, distance_weight, distance_cdist
    ) @ s.astype(np.float64)
    assert result.dtype == precision
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


def test_dense_reference_is_a_normalized_similarity_matrix():
    # sanity check of the reference: W in [0, 1], W~ symmetric, spectral radius <= 1
    graph1, graph2 = make_graph(N1, seed=1), make_graph(N2, seed=2)
    rng = np.random.default_rng(0)
    w_tilde = dense_w_tilde(
        dense_adj(graph1, graph2),
        [(0.5, rng.uniform(size=N1 * N2))],
        0.5,
        dense_distance_cdist(graph1, graph2, 5.0),
    )
    np.testing.assert_allclose(w_tilde, w_tilde.T)
    assert (w_tilde >= 0).all()
    assert np.abs(np.linalg.eigvalsh(w_tilde)).max() <= 1 + 1e-9


def test_does_not_modify_the_cross_distances():
    graph1, graph2 = make_graph(N1, seed=1), make_graph(N2, seed=2)
    product_graph = KroneckerProductGraph.build(graph1, graph2, np.float64, None)
    cdist = np.random.default_rng(0).uniform(size=(N1, N2))
    expected = cdist.copy()
    w_tilde = NormalizedSimilarityMatrix(
        product_graph, [(0.5, cdist), (0.5, cdist)], 0.0, np.float64
    )
    w_tilde @ np.ones(N1 * N2)
    np.testing.assert_array_equal(cdist, expected)
