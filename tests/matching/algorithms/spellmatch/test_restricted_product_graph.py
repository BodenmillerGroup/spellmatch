import numpy as np
import pytest
from _data import make_graph, make_points
from _dense import dense_adj, dense_distance_cdist
from scipy.spatial.distance import cdist

from spellmatch.matching.algorithms.spellmatch._restricted_product_graph import (
    RestrictedProductGraph,
)


def _cell_pairs(kind: str, n1: int, n2: int) -> np.ndarray:
    if kind == "all":
        return np.arange(n1 * n2)
    if kind == "random":
        rng = np.random.default_rng(42)
        return np.sort(rng.choice(n1 * n2, size=n1 * n2 // 3, replace=False))
    # spatially close cell pairs, as with max_spatial_cdist
    spatial_cdist = cdist(make_points(n1, seed=1), make_points(n2, seed=2))
    return np.flatnonzero(spatial_cdist <= 30.0)


@pytest.mark.parametrize("kind", ["all", "random", "spatial"])
@pytest.mark.parametrize("n1, n2", [(20, 30), (30, 20)])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_matches_dense_kronecker_product(kind, n1, n2, precision):
    graph1, graph2 = make_graph(n1, seed=1), make_graph(n2, seed=2)
    cell_pairs = _cell_pairs(kind, n1, n2)
    product_graph = RestrictedProductGraph.build(
        cell_pairs, graph1, graph2, precision, distance_cdiff_thres=5.0
    )
    ix = np.ix_(cell_pairs, cell_pairs)
    expected_adj = dense_adj(graph1, graph2)[ix]
    expected_distance_cdist = dense_distance_cdist(graph1, graph2, 5.0)[ix]
    assert len(product_graph) == len(cell_pairs)
    np.testing.assert_array_equal(product_graph.cell_pairs, cell_pairs)
    assert product_graph.adj.dtype == precision
    np.testing.assert_array_equal(product_graph.adj.toarray(), expected_adj)
    np.testing.assert_array_equal(product_graph.degrees, expected_adj.sum(axis=1))
    assert product_graph.distance_cdist.dtype == precision
    np.testing.assert_allclose(
        product_graph.distance_cdist.toarray(), expected_distance_cdist, atol=1e-6
    )


def test_without_distance_cdist():
    graph1, graph2 = make_graph(20, seed=1), make_graph(20, seed=2)
    product_graph = RestrictedProductGraph.build(
        np.arange(400), graph1, graph2, np.float32, distance_cdiff_thres=None
    )
    assert product_graph.distance_cdist is None


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_is_independent_of_chunk_size(chunk_size):
    graph1, graph2 = make_graph(20, seed=1), make_graph(30, seed=2)
    cell_pairs = _cell_pairs("random", 20, 30)
    expected = RestrictedProductGraph.build(
        cell_pairs, graph1, graph2, np.float64, distance_cdiff_thres=5.0
    )
    product_graph = RestrictedProductGraph.build(
        cell_pairs, graph1, graph2, np.float64, 5.0, chunk_size=chunk_size
    )
    np.testing.assert_array_equal(product_graph.adj.toarray(), expected.adj.toarray())
    np.testing.assert_array_equal(
        product_graph.distance_cdist.toarray(), expected.distance_cdist.toarray()
    )


def test_isolated_cells():
    # far apart cells without neighbors
    graph1 = make_graph(10, seed=1, extent=1000.0)
    graph2 = make_graph(10, seed=2)
    product_graph = RestrictedProductGraph.build(
        np.arange(100), graph1, graph2, np.float64, distance_cdiff_thres=5.0
    )
    expected_adj = dense_adj(graph1, graph2)
    np.testing.assert_array_equal(product_graph.adj.toarray(), expected_adj)
    assert (product_graph.degrees == 0).any()
