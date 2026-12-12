"""Cross-distances of the cell pairs (Eqs. 6, 8-10, 17)."""

import logging

import numpy as np
import pandas as pd
import pytest
from _data import make_intensities, make_points
from scipy.spatial.distance import cdist

from spellmatch.matching.algorithms.spellmatch import Spellmatch, SpellmatchException


def _standardize(intensities: pd.DataFrame) -> np.ndarray:
    return ((intensities - intensities.mean()) / intensities.std()).to_numpy()


def _cosine(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return 0.5 * cdist(x1, x2, metric="cosine")


def _correlation(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return 0.5 * cdist(x1, x2, metric="correlation")


def _svd_basis(z1: np.ndarray, z2: np.ndarray, k: int) -> np.ndarray:
    # right singular vectors of the standardized intensities of both images
    _, _, vt = np.linalg.svd(np.concatenate((z1, z2)), full_matrices=False)
    return vt[:k].T


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# candidate cell pairs (Eq. 17, max_spatial_cdist)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_candidate_cell_pairs_match_dense(precision):
    dtype = np.dtype(precision).type
    source_points = make_points(50, seed=1).to_numpy(dtype)
    target_points = make_points(60, seed=2).to_numpy(dtype)
    dense = cdist(source_points, target_points).astype(dtype)
    # thresholds at exactly the distance of some cell pairs (boundary ties)
    for max_spatial_cdist in [10.0, float(dense[3, 7]), float(dense[10, 20])]:
        spellmatch = Spellmatch(
            max_spatial_cdist=max_spatial_cdist, precision=precision
        )
        cell_pairs, spatial_cdist = spellmatch._find_candidate_cell_pairs(
            source_points, target_points
        )
        expected = np.flatnonzero(dense <= dtype(max_spatial_cdist))
        np.testing.assert_array_equal(cell_pairs, expected)
        assert spatial_cdist.dtype == dtype
        np.testing.assert_allclose(spatial_cdist, dense.ravel()[expected], rtol=1e-6)


def test_candidate_cell_pairs_at_exact_distance():
    spellmatch = Spellmatch(max_spatial_cdist=5.0)
    cell_pairs, spatial_cdist = spellmatch._find_candidate_cell_pairs(
        np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32),
        np.array([[3.0, 4.0], [100.0, 0.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(cell_pairs, [0])
    np.testing.assert_array_equal(spatial_cdist, [5.0])


def test_no_candidate_cell_pairs_raises():
    spellmatch = Spellmatch(max_spatial_cdist=1.0)
    with pytest.raises(SpellmatchException):
        spellmatch._find_candidate_cell_pairs(
            np.zeros((1, 2), dtype=np.float32), np.full((1, 2), 10, dtype=np.float32)
        )


# degree cross-distance (Eq. 6)


def test_degree_cdist():
    spellmatch = Spellmatch(degree_cdiff_thres=3)
    deg1 = np.array([3, 5, 0, 300], dtype=np.float32)
    deg2 = np.array([5, 3, 0], dtype=np.float32)
    expected = np.minimum((np.subtract.outer(deg1, deg2) / 3) ** 2, 1).ravel()
    np.testing.assert_allclose(
        spellmatch._compute_degree_cdist(deg1, deg2, None), expected
    )
    cell_pairs = np.array([0, 4, 9, 11])
    np.testing.assert_allclose(
        spellmatch._compute_degree_cdist(deg1, deg2, cell_pairs), expected[cell_pairs]
    )
    # no wrap-around for degrees 3 vs. 5
    assert expected[0] == pytest.approx(4 / 9)


# shared-marker intensity cross-distance (Eqs. 8-9)


def test_intensity_cdist_shared_reconstructed_correlation():
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(
        intensity_shared_pca_n_components=4,
        intensity_shared_metric="reconstructed_correlation",
        precision="float64",
    )
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    z1, z2 = _standardize(intensities1), _standardize(intensities2)
    v = _svd_basis(z1, z2, 4)
    expected = _correlation(z1 @ v @ v.T, z2 @ v @ v.T)
    np.testing.assert_allclose(result.compute(), expected.ravel(), atol=1e-6)


def test_intensity_cdist_shared_cosine():
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(
        intensity_shared_pca_n_components=4,
        intensity_shared_metric="cosine",
        precision="float64",
    )
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    z1, z2 = _standardize(intensities1), _standardize(intensities2)
    v = _svd_basis(z1, z2, 4)
    # cosine between the embeddings = cosine between the reconstructions
    np.testing.assert_allclose(result.compute(), _cosine(z1 @ v, z2 @ v).ravel())
    np.testing.assert_allclose(
        result.compute(), _cosine(z1 @ v @ v.T, z2 @ v @ v.T).ravel()
    )


@pytest.mark.parametrize(
    "metric", ["correlation", "cosine", "reconstructed_correlation"]
)
def test_intensity_cdist_shared_is_reproducible_at_full_rank(metric):
    # full rank: randomized SVD solver
    intensities1 = make_intensities(30, 5, seed=1)
    intensities2 = make_intensities(40, 5, seed=2)
    spellmatch = Spellmatch(
        intensity_shared_pca_n_components=5, intensity_shared_metric=metric
    )
    result1 = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    result2 = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    np.testing.assert_array_equal(result1.compute(), result2.compute())


def test_intensity_cdist_shared_full_rank_matches_standardized_intensities():
    intensities1 = make_intensities(30, 5, seed=1)
    intensities2 = make_intensities(40, 5, seed=2)
    z1, z2 = _standardize(intensities1), _standardize(intensities2)
    for metric, expected in [
        ("cosine", _cosine(z1, z2)),
        ("reconstructed_correlation", _correlation(z1, z2)),
    ]:
        spellmatch = Spellmatch(
            intensity_shared_pca_n_components=5,
            intensity_shared_metric=metric,
            precision="float64",
        )
        result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
        np.testing.assert_allclose(result.compute(), expected.ravel(), atol=1e-6)


def test_intensity_cdist_shared_standardizes_per_image():
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(intensity_shared_pca_n_components=4, precision="float64")
    expected = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    result = spellmatch._compute_intensity_cdist_shared(
        intensities1, 3 * intensities2 + 7
    )
    np.testing.assert_allclose(result.compute(), expected.compute(), atol=1e-6)


def test_intensity_cdist_shared_uses_shared_markers_only():
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(intensity_shared_pca_n_components=4, precision="float64")
    expected = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    intensities1["extra"] = 1.0
    result = spellmatch._compute_intensity_cdist_shared(
        intensities1, intensities2[intensities2.columns[::-1]]
    )
    np.testing.assert_allclose(result.compute(), expected.compute(), atol=1e-6)


def test_intensity_cdist_shared_excludes_constant_markers(caplog):
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(intensity_shared_pca_n_components=4, precision="float64")
    expected = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    # constant in either image
    intensities1["m_const1"] = 1.0
    intensities2["m_const1"] = np.arange(40.0)
    intensities1["m_const2"] = np.arange(30.0)
    intensities2["m_const2"] = 1.0
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    np.testing.assert_allclose(result.compute(), expected.compute(), atol=1e-6)
    messages = [w for w in _warnings(caplog) if "without variance" in w]
    assert len(messages) == 1
    assert "m_const1" in messages[0] and "m_const2" in messages[0]


def test_intensity_cdist_shared_without_variance_raises():
    intensities1 = make_intensities(30, 2, seed=1) * 0 + 1
    intensities2 = make_intensities(40, 2, seed=2)
    with pytest.raises(SpellmatchException):
        Spellmatch()._compute_intensity_cdist_shared(intensities1, intensities2)


def test_intensity_cdist_shared_with_one_marker(caplog):
    intensities1 = make_intensities(30, 1, seed=1)
    intensities2 = make_intensities(40, 1, seed=2)
    spellmatch = Spellmatch(intensity_1d_cdiff_thres_sd=2.0, precision="float64")
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    z1, z2 = _standardize(intensities1)[:, 0], _standardize(intensities2)[:, 0]
    thres = 2.0 * np.std(np.concatenate((z1, z2)))
    expected = np.minimum((np.subtract.outer(z1, z2) / thres) ** 2, 1)
    np.testing.assert_allclose(result.compute(), expected.ravel())
    assert any("Only one shared marker" in w for w in _warnings(caplog))


def test_intensity_cdist_shared_with_two_markers(caplog):
    intensities1 = make_intensities(30, 2, seed=1)
    intensities2 = make_intensities(40, 2, seed=2)
    # a cell at the mean of both markers: zero vector after standardization
    intensities1.iloc[0] = intensities1.iloc[1:].mean()
    intensities1.iloc[0] = intensities1.mean()
    spellmatch = Spellmatch(precision="float64")
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    z1, z2 = _standardize(intensities1), _standardize(intensities2)
    expected = _cosine(z1, z2)
    expected[np.isnan(expected)] = 0.5
    np.testing.assert_allclose(result.compute(), expected.ravel(), atol=1e-6)
    assert any("Only two shared markers" in w for w in _warnings(caplog))


def test_intensity_cdist_shared_with_one_svd_component(caplog):
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(intensity_shared_pca_n_components=1, precision="float64")
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    z1, z2 = _standardize(intensities1), _standardize(intensities2)
    v = _svd_basis(z1, z2, 1)
    e1, e2 = (z1 @ v)[:, 0], (z2 @ v)[:, 0]
    thres = 2.0 * np.std(np.concatenate((e1, e2)))
    expected = np.minimum((np.subtract.outer(e1, e2) / thres) ** 2, 1)
    np.testing.assert_allclose(result.compute(), expected.ravel(), atol=1e-6)
    assert any("Only one SVD component" in w for w in _warnings(caplog))


def test_intensity_cdist_shared_with_two_svd_components(caplog):
    intensities1 = make_intensities(30, 8, seed=1)
    intensities2 = make_intensities(40, 8, seed=2)
    spellmatch = Spellmatch(intensity_shared_pca_n_components=2, precision="float64")
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    z1, z2 = _standardize(intensities1), _standardize(intensities2)
    v = _svd_basis(z1, z2, 2)
    np.testing.assert_allclose(
        result.compute(), _cosine(z1 @ v, z2 @ v).ravel(), atol=1e-6
    )
    assert any("Only two SVD components" in w for w in _warnings(caplog))


def test_intensity_cdist_shared_with_more_components_than_markers(caplog):
    intensities1 = make_intensities(30, 4, seed=1)
    intensities2 = make_intensities(40, 4, seed=2)
    spellmatch = Spellmatch(intensity_shared_pca_n_components=10)
    result = spellmatch._compute_intensity_cdist_shared(intensities1, intensities2)
    assert result.x1.shape[1] == 4
    assert any("continuing with 4 intensity components" in w for w in _warnings(caplog))


# all-marker intensity cross-distance (Eq. 10)


def _linearly_related_intensities(n: int = 60):
    # target intensities: a linear mixture of the source intensities (different panels)
    points = make_points(n, seed=1)
    intensities1 = make_intensities(n, 6, seed=1, index=points.index)
    mixing = np.random.default_rng(3).normal(size=(6, 5))
    intensities2 = pd.DataFrame(
        intensities1.to_numpy() @ mixing,
        index=points.index,
        columns=[f"t{i}" for i in range(5)],
    )
    return points, intensities1, intensities2


def test_intensity_cdist_all_matches_true_cell_pairs():
    points, intensities1, intensities2 = _linearly_related_intensities()
    spellmatch = Spellmatch(
        intensity_all_cca_fit_k_closest=60,
        intensity_all_cca_fit_k_most_certain=40,
        intensity_all_cca_n_components=4,
    )
    result = spellmatch._compute_intensity_cdist_all(
        points, points, intensities1, intensities2
    )
    cdist_all = result.compute().reshape(60, 60)
    assert result.metric == "cosine"
    assert cdist_all.min() >= 0 and cdist_all.max() <= 1
    # true cell pairs are much closer than other cell pairs
    assert np.diagonal(cdist_all).max() < 0.05
    assert np.median(cdist_all) > 0.3
    assert np.mean(cdist_all.argmin(axis=1) == np.arange(60)) >= 0.8


def test_intensity_cdist_all_limits(caplog):
    points, intensities1, intensities2 = _linearly_related_intensities(20)
    spellmatch = Spellmatch(
        intensity_all_cca_fit_k_closest=100,
        intensity_all_cca_fit_k_most_certain=50,
        intensity_all_cca_n_components=10,
    )
    result = spellmatch._compute_intensity_cdist_all(
        points, points, intensities1, intensities2
    )
    messages = _warnings(caplog)
    assert any("closest cells for fitting the CCA (100)" in w for w in messages)
    assert any("most certain cells for fitting the CCA (50)" in w for w in messages)
    assert any("source intensity features (6)" in w for w in messages)
    assert any("target intensity features (5)" in w for w in messages)
    assert result.x1.shape[1] == 5


# as many components as fit cells: degenerate CCA
@pytest.mark.filterwarnings("ignore::UserWarning", "ignore::RuntimeWarning")
def test_intensity_cdist_all_with_few_fit_cells(caplog):
    points, intensities1, intensities2 = _linearly_related_intensities()
    spellmatch = Spellmatch(
        intensity_all_cca_fit_k_most_certain=3, intensity_all_cca_n_components=4
    )
    result = spellmatch._compute_intensity_cdist_all(
        points, points, intensities1, intensities2
    )
    assert any("cells for fitting the CCA (3)" in w for w in _warnings(caplog))
    assert result.x1.shape[1] == 3


@pytest.mark.parametrize(
    "n_components, metric, expected_metric, expected_warning",
    [
        (1, "cosine", "thresholded_difference", "Only one CCA component"),
        (2, "correlation", "cosine", "Only two CCA components"),
        (2, "cosine", "cosine", None),
        (3, "correlation", "correlation", None),
    ],
)
def test_intensity_cdist_all_with_few_components(
    caplog, n_components, metric, expected_metric, expected_warning
):
    points, intensities1, intensities2 = _linearly_related_intensities()
    spellmatch = Spellmatch(
        intensity_all_cca_n_components=n_components, intensity_all_metric=metric
    )
    result = spellmatch._compute_intensity_cdist_all(
        points, points, intensities1, intensities2
    )
    assert result.metric == expected_metric
    messages = _warnings(caplog)
    if expected_warning is not None:
        assert any(expected_warning in w for w in messages)
    else:
        assert not any("CCA component" in w for w in messages)


def test_intensity_cdist_all_with_one_target_cell_raises():
    points, intensities1, intensities2 = _linearly_related_intensities()
    with pytest.raises(SpellmatchException):
        Spellmatch()._compute_intensity_cdist_all(
            points, points.iloc[:1], intensities1, intensities2.iloc[:1]
        )


def test_cca_convergence_warning_is_logged_once(caplog):
    points, intensities1, intensities2 = _linearly_related_intensities()
    intensities2 += np.random.default_rng(0).normal(size=intensities2.shape)
    spellmatch = Spellmatch(cca_max_iter=1, cca_tol=0)
    for _ in range(2):
        spellmatch._compute_intensity_cdist_all(
            points, points, intensities1, intensities2
        )
    assert len([w for w in _warnings(caplog) if "CCA did not converge" in w]) == 1
