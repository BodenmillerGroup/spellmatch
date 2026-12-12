import numpy as np
import pandas as pd
import pytest
import xarray as xr
from _data import make_graph, make_points
from _dense import dense_adj, dense_distance_cdist
from scipy.spatial.distance import cdist

from spellmatch.matching.algorithms.spellmatch._kronecker_product_graph import (
    KroneckerProductGraph,
    _KroneckerDistanceCrossDistance,
    _KroneckerProduct,
)
from spellmatch.sparse_graph import SparseGraph


def _graph_with_self_loops(n: int, seed: int) -> SparseGraph:
    points = make_points(n, seed=seed)
    dists = cdist(points, points)
    coords = {"a": points.index.to_numpy(), "b": points.index.to_numpy()}
    return SparseGraph.from_dataarrays(
        xr.DataArray(dists <= 25.0, coords=coords, dims=("a", "b")),
        xr.DataArray(dists, coords=coords, dims=("a", "b")),
    )


def _graph_with_line(xs: list[float]) -> SparseGraph:
    # cells on a line, all adjacent: distances |x_a - x_b|
    points = pd.DataFrame({"x": xs, "y": 0.0}, index=np.arange(1, len(xs) + 1))
    return SparseGraph.from_points(None, points, 1000.0)


@pytest.mark.parametrize("n1, n2", [(20, 30), (30, 20)])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_kronecker_product_matches_dense(n1, n2, precision):
    graph1, graph2 = make_graph(n1, seed=1), make_graph(n2, seed=2)
    adj = _KroneckerProduct(graph1.adj.astype(precision), graph2.adj.astype(precision))
    v = np.random.default_rng(0).uniform(size=n1 * n2).astype(precision)
    result = adj @ v
    assert result.dtype == precision
    np.testing.assert_allclose(result, dense_adj(graph1, graph2) @ v, rtol=1e-5)


@pytest.mark.parametrize("n1, n2", [(20, 30), (30, 20)])
def test_degrees(n1, n2):
    graph1, graph2 = make_graph(n1, seed=1), make_graph(n2, seed=2)
    product_graph = KroneckerProductGraph.build(graph1, graph2, np.float32, None)
    assert len(product_graph) == n1 * n2
    np.testing.assert_array_equal(
        product_graph.degrees, dense_adj(graph1, graph2).sum(axis=1)
    )
    assert product_graph.distance_cdist is None


@pytest.mark.parametrize(
    "graphs",
    [
        lambda: (make_graph(20, seed=1), make_graph(30, seed=2)),
        lambda: (make_graph(30, seed=1), make_graph(20, seed=2)),
        lambda: (_graph_with_self_loops(20, 1), _graph_with_self_loops(25, 2)),
    ],
    ids=["n1<n2", "n1>n2", "self-loops"],
)
@pytest.mark.parametrize("distance_cdiff_thres", [1.0, 5.0, 20.0])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_distance_cdist_matches_dense(graphs, distance_cdiff_thres, precision):
    graph1, graph2 = graphs()
    product_graph = KroneckerProductGraph.build(
        graph1, graph2, precision, distance_cdiff_thres
    )
    u = np.random.default_rng(0).uniform(size=len(product_graph)).astype(precision)
    result = product_graph.distance_cdist @ u
    expected = dense_distance_cdist(graph1, graph2, distance_cdiff_thres) @ u
    assert result.dtype == precision
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_distance_cdist_without_correction():
    # all neighbor distances differ by less than the threshold
    graph1, graph2 = make_graph(20, seed=1), make_graph(20, seed=2)
    distance_cdist = _KroneckerDistanceCrossDistance.build(graph1, graph2, 100.0)
    assert distance_cdist.correction is None
    u = np.random.default_rng(0).uniform(size=400)
    np.testing.assert_allclose(
        distance_cdist @ u, dense_distance_cdist(graph1, graph2, 100.0) @ u
    )


@pytest.mark.parametrize(
    "xs1, xs2, distance_cdiff_thres",
    [
        ([0, 1, 3, 6, 10], [0, 2, 3, 7], 1.0),
        ([0, 1, 3, 6, 10], [0, 2, 3, 7], 2.0),
        # not exactly representable: differences at the threshold are rounded
        ([0, 0.1, 0.3, 0.6, 1.0], [0, 0.2, 0.3, 0.7], 0.1),
    ],
)
def test_distance_cdist_with_ties_at_the_threshold(xs1, xs2, distance_cdiff_thres):
    # many neighbor distances differ by exactly the threshold
    graph1 = _graph_with_line(xs1)
    graph2 = _graph_with_line(xs2)
    distance_cdist = _KroneckerDistanceCrossDistance.build(
        graph1, graph2, distance_cdiff_thres
    )
    assert (distance_cdist.correction.data >= 0).all()
    u = np.random.default_rng(0).uniform(size=20)
    expected = dense_distance_cdist(graph1, graph2, distance_cdiff_thres) @ u
    np.testing.assert_allclose(distance_cdist @ u, expected)


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
def test_correction_is_independent_of_chunk_size(chunk_size):
    graph1, graph2 = make_graph(20, seed=1), make_graph(30, seed=2)
    expected = _KroneckerDistanceCrossDistance.build(graph1, graph2, 5.0).correction
    correction = _KroneckerDistanceCrossDistance.build(
        graph1, graph2, 5.0, chunk_size=chunk_size
    ).correction
    np.testing.assert_array_equal(correction.toarray(), expected.toarray())


def test_distance_cdist_is_computed_in_float64():
    # long, nearly equal neighbor distances: the expansion of (E1 - E2)^2 cancels
    points1 = make_points(15, seed=1, extent=5000.0)
    points2 = points1 + np.random.default_rng(2).normal(scale=0.1, size=points1.shape)
    graph1 = SparseGraph.from_points(None, points1, 2000.0)
    graph2 = SparseGraph.from_points(None, points2, 2000.0)
    product_graph = KroneckerProductGraph.build(graph1, graph2, np.float32, 0.5)
    u = np.random.default_rng(0).uniform(size=len(product_graph)).astype(np.float32)
    expected = dense_distance_cdist(graph1, graph2, 0.5) @ u.astype(np.float64)
    np.testing.assert_allclose(
        product_graph.distance_cdist @ u, expected, rtol=1e-5, atol=1e-4
    )
