import numpy as np
import pandas as pd
import xarray as xr
from _data import make_points
from scipy.spatial.distance import cdist

from spellmatch.sparse_graph import SparseGraph


def test_from_points_matches_dense_distances():
    points = make_points(40)
    graph = SparseGraph.from_points("graph", points, 25.0)
    dists = cdist(points, points)
    expected_adj = (dists <= 25.0) & ~np.eye(len(points), dtype=bool)
    assert graph.name == "graph"
    np.testing.assert_array_equal(graph.labels, points.index)
    np.testing.assert_array_equal(graph.adj.toarray(), expected_adj)
    np.testing.assert_allclose(graph.dists.toarray(), np.where(expected_adj, dists, 0))
    np.testing.assert_array_equal(graph.degrees, expected_adj.sum(axis=1))
    assert len(graph) == len(points)


def test_from_points_shares_the_sparsity_pattern_of_adj_and_dists():
    points = make_points(40)
    graph = SparseGraph.from_points("graph", points, 25.0)
    np.testing.assert_array_equal(graph.adj.indptr, graph.dists.indptr)
    np.testing.assert_array_equal(graph.adj.indices, graph.dists.indices)
    assert graph.adj.dtype == bool


def test_from_points_keeps_zero_distances():
    points = pd.DataFrame([[0.0, 0.0], [0.0, 0.0], [3.0, 0.0]], index=[5, 6, 7])
    graph = SparseGraph.from_points(None, points, 4.0)
    np.testing.assert_array_equal(graph.degrees, [2, 2, 2])
    assert graph.dists.nnz == graph.adj.nnz
    assert graph.dists[0, 1] == 0


def test_from_dataarrays():
    points = make_points(20)
    dists = cdist(points, points)
    adj = (dists <= 25.0) & ~np.eye(len(points), dtype=bool)
    coords = {"a": points.index.to_numpy(), "b": points.index.to_numpy()}
    graph = SparseGraph.from_dataarrays(
        xr.DataArray(adj, coords=coords, dims=("a", "b"), name="graph"),
        xr.DataArray(dists, coords=coords, dims=("a", "b")),
    )
    assert graph.name == "graph"
    np.testing.assert_array_equal(graph.labels, points.index)
    np.testing.assert_array_equal(graph.adj.toarray(), adj)
    np.testing.assert_allclose(graph.dists.toarray(), np.where(adj, dists, 0))
    np.testing.assert_array_equal(graph.adj.indices, graph.dists.indices)


def test_from_dataarrays_without_dists():
    adj = np.array([[False, True], [True, False]])
    graph = SparseGraph.from_dataarrays(
        xr.DataArray(adj, coords={"a": [1, 2], "b": [1, 2]}, dims=("a", "b"))
    )
    assert graph.dists is None
    np.testing.assert_array_equal(graph.degrees, [1, 1])
