import warnings

import numpy as np
import pytest

from spellmatch.matching.algorithms.spellmatch._cell_pair_cross_distances import (
    CellPairCrossDistances,
)


def _embeddings(n1: int = 20, n2: int = 30, dim: int = 5) -> tuple:
    rng = np.random.default_rng(0)
    return rng.normal(size=(n1, dim)), rng.normal(size=(n2, dim))


def _reference(x1: np.ndarray, x2: np.ndarray, metric: str) -> np.ndarray:
    if metric == "correlation":
        x1 = x1 - x1.mean(axis=1, keepdims=True)
        x2 = x2 - x2.mean(axis=1, keepdims=True)
    x1 = x1 / np.linalg.norm(x1, axis=1, keepdims=True)
    x2 = x2 / np.linalg.norm(x2, axis=1, keepdims=True)
    return 0.5 * (1 - x1 @ x2.T)


@pytest.mark.parametrize("metric", ["cosine", "correlation"])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_all_cell_pairs(metric, precision):
    x1, x2 = _embeddings()
    cdist = CellPairCrossDistances(x1, x2, metric, precision).compute()
    assert cdist.dtype == precision
    assert cdist.shape == (20 * 30,)
    np.testing.assert_allclose(
        cdist, _reference(x1, x2, metric).ravel(), rtol=1e-5, atol=1e-6
    )
    assert cdist.min() >= 0 and cdist.max() <= 1


@pytest.mark.parametrize("metric", ["cosine", "correlation", "thresholded_difference"])
@pytest.mark.parametrize("chunk_size", [1, 7, 2**16])
def test_given_cell_pairs_match_all_cell_pairs(metric, chunk_size):
    x1, x2 = _embeddings(dim=1 if metric == "thresholded_difference" else 5)
    cdists = CellPairCrossDistances(x1, x2, metric, np.float64, thres=1.0)
    cell_pairs = np.sort(
        np.random.default_rng(1).choice(20 * 30, size=100, replace=False)
    )
    cdist = cdists.compute(cell_pairs, chunk_size=chunk_size)
    np.testing.assert_allclose(cdist, cdists.compute()[cell_pairs])


def test_thresholded_difference():
    x1 = np.array([[0.0], [1.0], [5.0]])
    x2 = np.array([[0.0], [2.0]])
    cdist = CellPairCrossDistances(
        x1, x2, "thresholded_difference", np.float64, thres=2.0
    ).compute()
    expected = np.minimum((np.subtract.outer(x1[:, 0], x2[:, 0]) / 2.0) ** 2, 1)
    np.testing.assert_allclose(cdist, expected.ravel())


def test_thresholded_difference_of_constant_values():
    x1, x2 = np.zeros((3, 1)), np.zeros((2, 1))
    cdists = CellPairCrossDistances(
        x1, x2, "thresholded_difference", np.float64, thres=0.0
    )
    np.testing.assert_array_equal(cdists.compute(), 0)
    np.testing.assert_array_equal(cdists.compute(np.array([0, 5])), 0)


def test_nan_value_replaces_undefined_distances_without_warnings():
    x1 = np.array([[0.0, 0.0], [1.0, 0.0]])
    x2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    cdists = CellPairCrossDistances(x1, x2, "cosine", np.float64, nan_value=0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cdist_all = cdists.compute()
        cdist_pairs = cdists.compute(np.arange(4))
    expected = [0.5, 0.5, 0.5, 0.5]  # zero vectors and orthogonal vectors
    np.testing.assert_allclose(cdist_all, expected)
    np.testing.assert_allclose(cdist_pairs, expected)
