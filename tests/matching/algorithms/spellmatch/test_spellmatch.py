"""Graph matching with Spellmatch (Algorithm 1, Eqs. 1-19)."""

import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from _data import make_intensities, make_point_pair
from _dense import dense_adj, dense_distance_cdist, dense_w_tilde
from scipy.spatial.distance import cdist
from skimage.transform import (
    AffineTransform,
    EuclideanTransform,
    ProjectiveTransform,
    SimilarityTransform,
)

from spellmatch.matching.algorithms._algorithms import _preserves_distances
from spellmatch.matching.algorithms.spellmatch import Spellmatch, SpellmatchException
from spellmatch.matching.algorithms.spellmatch._kronecker_product_graph import (
    KroneckerProductGraph,
)
from spellmatch.matching.algorithms.spellmatch._restricted_product_graph import (
    RestrictedProductGraph,
)
from spellmatch.sparse_graph import SparseGraph

ADJ_RADIUS = 20.0


def _spellmatch(**kwargs) -> Spellmatch:
    # one iteration of the rigid graph alignment, converged fixed point iteration
    kwargs = {
        "adj_radius": ADJ_RADIUS,
        "filter_outliers": False,
        "max_iter": 1,
        "opt_max_iter": 10000,
        "opt_tol": 1e-12,
        "precision": "float64",
        **kwargs,
    }
    return Spellmatch(**kwargs)


def _match(spellmatch: Spellmatch, source_points, target_points, **kwargs):
    kwargs = {"prior_transform": EuclideanTransform(), **kwargs}
    return spellmatch.match_points(
        "source", "target", source_points, target_points, **kwargs
    )


def _reference_scores(
    source_points: pd.DataFrame,
    target_points: pd.DataFrame,
    *,
    alpha: float = 0.8,
    degree_weight: float = 0.0,
    degree_cdiff_thres: float = 3.0,
    distance_weight: float = 0.0,
    distance_cdiff_thres: float = 5.0,
    spatial_cdist_prior_thres: float | None = None,
    max_spatial_cdist: float | None = None,
    intensity_weight: float = 0.0,
    intensity_cdist: np.ndarray | None = None,
) -> np.ndarray:
    """Dense fixed point s* = (1 - alpha) (I - alpha W~)^-1 h (Algorithm 1)."""
    graph1 = SparseGraph.from_points(None, source_points, ADJ_RADIUS)
    graph2 = SparseGraph.from_points(None, target_points, ADJ_RADIUS)
    n1, n2 = len(graph1), len(graph2)
    spatial_cdist = cdist(source_points, target_points).ravel()
    cell_pairs = np.arange(n1 * n2)
    if max_spatial_cdist is not None:
        cell_pairs = np.flatnonzero(spatial_cdist <= max_spatial_cdist)
    ix = np.ix_(cell_pairs, cell_pairs)
    adj = dense_adj(graph1, graph2)[ix]
    # cell pair cross-distances: degree (Eq. 6), intensity (Eq. 11)
    cell_pair_cdists = []
    if degree_weight > 0:
        degree_cdist = np.subtract.outer(graph1.degrees, graph2.degrees).ravel()
        degree_cdist = np.minimum((degree_cdist / degree_cdiff_thres) ** 2, 1)
        cell_pair_cdists.append((degree_weight, degree_cdist[cell_pairs]))
    if intensity_weight > 0:
        cell_pair_cdists.append((intensity_weight, intensity_cdist[cell_pairs]))
    distance_cdist = None
    if distance_weight > 0:
        distance_cdist = dense_distance_cdist(graph1, graph2, distance_cdiff_thres)
        distance_cdist = distance_cdist[ix]
    w_tilde = dense_w_tilde(adj, cell_pair_cdists, distance_weight, distance_cdist)
    # spatial alignment prior (Eqs. 17-19)
    if spatial_cdist_prior_thres is not None:
        h = 1 - np.minimum(
            (spatial_cdist[cell_pairs] / spatial_cdist_prior_thres) ** 2, 1
        )
    else:
        h = np.ones(len(cell_pairs))
    h /= h.sum()
    s = (1 - alpha) * np.linalg.solve(np.eye(len(cell_pairs)) - alpha * w_tilde, h)
    scores = np.zeros(n1 * n2)
    scores[cell_pairs] = s
    return scores.reshape(n1, n2)


@pytest.fixture(scope="module")
def points() -> tuple[pd.DataFrame, pd.DataFrame]:
    return make_point_pair(30)


# scores (Algorithm 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"alpha": 0.5},
        {"degree_weight": 1.0},
        {"distance_weight": 1.0},
        {"degree_weight": 0.3, "distance_weight": 0.7, "distance_cdiff_thres": 2.0},
        {"spatial_cdist_prior_thres": 15.0},
        {"max_spatial_cdist": 20.0},
        {
            "degree_weight": 0.5,
            "distance_weight": 0.5,
            "spatial_cdist_prior_thres": 15.0,
            "max_spatial_cdist": 20.0,
        },
    ],
)
def test_scores_match_dense_fixed_point(points, kwargs):
    source_points, target_points = points
    info, scores = _match(_spellmatch(**kwargs), source_points, target_points)
    expected = _reference_scores(source_points, target_points, **kwargs)
    np.testing.assert_allclose(scores.to_numpy(), expected, rtol=1e-6, atol=1e-10)
    assert info["opt_converged"]
    assert info["lambda"] is None


def test_scores_with_intensities_match_dense_fixed_point(points):
    source_points, target_points = points
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    target_intensities = source_intensities * 2 + 1
    spellmatch = _spellmatch(
        intensity_weight=1.0,
        intensity_interp_lmd=0.3,
        intensity_shared_pca_n_components=4,
        intensity_all_cca_fit_k_closest=30,
        intensity_all_cca_fit_k_most_certain=20,
        intensity_all_cca_n_components=4,
    )
    info, scores = _match(
        spellmatch,
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=target_intensities,
    )
    # D_intensity = λ D_intensity^(shared) + (1 - λ) D_intensity^(all) (Eq. 11)
    intensity_cdist = (
        0.3
        * spellmatch._compute_intensity_cdist_shared(
            source_intensities, target_intensities
        ).compute()
        + 0.7
        * spellmatch._compute_intensity_cdist_all(
            source_points, target_points, source_intensities, target_intensities
        ).compute()
    )
    expected = _reference_scores(
        source_points,
        target_points,
        intensity_weight=1.0,
        intensity_cdist=intensity_cdist,
    )
    np.testing.assert_allclose(scores.to_numpy(), expected, rtol=1e-6, atol=1e-10)
    assert info["lambda"] == 0.3


def test_scores_with_alpha_zero_are_the_spatial_prior(points):
    source_points, target_points = points
    _, scores = _match(
        _spellmatch(alpha=0.0, spatial_cdist_prior_thres=15.0),
        source_points,
        target_points,
    )
    h = 1 - np.minimum((cdist(source_points, target_points) / 15.0) ** 2, 1)
    np.testing.assert_allclose(scores.to_numpy(), h / h.sum())


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_scores_coords_and_dtype(points, precision):
    source_points, target_points = points
    _, scores = _match(
        _spellmatch(precision=precision, opt_tol=1e-6), source_points, target_points
    )
    assert scores.dtype == np.dtype(precision)
    assert scores.dims == ("source", "target")
    np.testing.assert_array_equal(scores.coords["source"], source_points.index)
    np.testing.assert_array_equal(scores.coords["target"], target_points.index)


# maximum spatial cross-distance (hard constraint)


def test_max_spatial_cdist_is_a_hard_constraint(points):
    source_points, target_points = points
    _, scores = _match(
        _spellmatch(max_spatial_cdist=10.0, degree_weight=1.0),
        source_points,
        target_points,
    )
    within = cdist(source_points, target_points) <= 10.0
    assert (scores.to_numpy()[~within] == 0).all()
    assert (scores.to_numpy()[within] > 0).any()


def test_max_spatial_cdist_without_effect_matches_unconstrained(points):
    source_points, target_points = points
    kwargs = {"degree_weight": 0.5, "distance_weight": 0.5}
    _, expected = _match(_spellmatch(**kwargs), source_points, target_points)
    _, scores = _match(
        _spellmatch(max_spatial_cdist=1000.0, **kwargs), source_points, target_points
    )
    np.testing.assert_allclose(scores.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_no_candidates_within_spatial_prior_raises(points):
    source_points, target_points = points
    with pytest.raises(SpellmatchException):
        _match(
            _spellmatch(spatial_cdist_prior_thres=1e-3),
            source_points,
            target_points + 100,
        )


# without a spatial transform (prior_transform="estimate", first iteration)


def test_no_spatial_information_without_transform(points):
    source_points, target_points = points
    kwargs = {"degree_weight": 1.0}
    _, expected = _match(_spellmatch(**kwargs), source_points, target_points + 100)
    _, scores = _match(
        _spellmatch(spatial_cdist_prior_thres=15.0, max_spatial_cdist=10.0, **kwargs),
        source_points,
        target_points + 100,
        prior_transform="estimate",
    )
    np.testing.assert_allclose(scores.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_shared_markers_only_without_transform(points):
    source_points, target_points = points
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    info, _ = _match(
        _spellmatch(intensity_weight=1.0, intensity_interp_lmd=11),
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=source_intensities,
        prior_transform="estimate",
    )
    assert info["lambda"] == 1.0


# intensity interpolation λ (Eq. 11)


@pytest.mark.parametrize("intensity_interp_lmd", [0.0, 1.0, 0.5])
def test_fixed_lambda(points, intensity_interp_lmd):
    source_points, target_points = points
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    info, _ = _match(
        _spellmatch(intensity_weight=1.0, intensity_interp_lmd=intensity_interp_lmd),
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=source_intensities,
    )
    assert info["lambda"] == intensity_interp_lmd


@pytest.mark.parametrize("intensity_interp_lmd", [3, 3.0])
def test_automatic_lambda(points, intensity_interp_lmd):
    source_points, target_points = points
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    spellmatch = _spellmatch(
        intensity_weight=1.0,
        intensity_interp_lmd=intensity_interp_lmd,
        intensity_interp_cca_n_components=4,
    )
    info, scores = _match(
        spellmatch,
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=source_intensities,
    )
    assert info["lambda"] in (0.0, 0.5, 1.0)
    # the scores of the selected λ
    spellmatch.intensity_interp_lmd = info["lambda"]
    _, expected = _match(
        spellmatch,
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=source_intensities,
    )
    np.testing.assert_array_equal(scores.to_numpy(), expected.to_numpy())


# graph matching mode


def _dataarrays(points: pd.DataFrame) -> tuple[xr.DataArray, xr.DataArray]:
    dists = cdist(points, points)
    coords = {"a": points.index.to_numpy(), "b": points.index.to_numpy()}
    adj = (dists <= ADJ_RADIUS) & ~np.eye(len(points), dtype=bool)
    return (
        xr.DataArray(adj, coords=coords, dims=("a", "b")),
        xr.DataArray(dists, coords=coords, dims=("a", "b")),
    )


def test_match_graphs_matches_match_points(points):
    source_points, target_points = points
    kwargs = {"degree_weight": 0.5, "distance_weight": 0.5}
    _, expected = _match(_spellmatch(**kwargs), source_points, target_points)
    source_adj, source_dists = _dataarrays(source_points)
    target_adj, target_dists = _dataarrays(target_points)
    _, scores = _spellmatch(**kwargs).match_graphs(
        source_adj, target_adj, source_dists=source_dists, target_dists=target_dists
    )
    np.testing.assert_allclose(scores.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_match_graphs_requires_distances(points):
    source_adj, _ = _dataarrays(points[0])
    target_adj, _ = _dataarrays(points[1])
    with pytest.raises(SpellmatchException):
        _spellmatch(distance_weight=1.0).match_graphs(source_adj, target_adj)


def test_match_graphs_without_points_raises_for_spatial_cdist(points):
    source_adj, _ = _dataarrays(points[0])
    target_adj, _ = _dataarrays(points[1])
    with pytest.raises(SpellmatchException):
        _spellmatch(max_spatial_cdist=10.0).match_graphs(source_adj, target_adj)


@pytest.mark.parametrize("intensity_interp_lmd", [0.0, 0.5, 1.0, 11])
def test_intensities_are_required(points, intensity_interp_lmd):
    source_points, target_points = points
    spellmatch = _spellmatch(
        intensity_weight=1.0, intensity_interp_lmd=intensity_interp_lmd
    )
    with pytest.raises(SpellmatchException):
        _match(spellmatch, source_points, target_points)


def test_match_graphs_without_points_raises_for_all_marker_intensities(points):
    source_adj, _ = _dataarrays(points[0])
    target_adj, _ = _dataarrays(points[1])
    intensities = make_intensities(30, 8, seed=1, index=points[0].index)
    with pytest.raises(SpellmatchException):
        _spellmatch(intensity_weight=1.0, intensity_interp_lmd=0.0).match_graphs(
            source_adj,
            target_adj,
            source_intensities=intensities,
            target_intensities=intensities,
        )


def test_automatic_lambda_with_more_components_than_markers(points, caplog):
    source_points, target_points = points
    source_intensities = make_intensities(30, 6, seed=1, index=source_points.index)
    target_intensities = make_intensities(30, 5, seed=2, index=target_points.index)
    target_intensities.columns = source_intensities.columns[:5]
    info, _ = _match(
        _spellmatch(
            intensity_weight=1.0,
            intensity_interp_lmd=3,
            intensity_interp_cca_n_components=10,
            intensity_all_cca_n_components=4,
        ),
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=target_intensities,
    )
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("lambda estimation (10)" in m and "source" in m for m in messages)
    assert any("lambda estimation (6)" in m and "target" in m for m in messages)
    assert info["lambda"] in (0.0, 0.5, 1.0)


# warnings


def test_warnings_are_logged_once_per_run(points, caplog):
    source_points, target_points = points
    spellmatch = _spellmatch(
        opt_max_iter=1,
        intensity_weight=1.0,
        intensity_interp_lmd=3,
        intensity_interp_cca_n_components=4,
    )
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    for _ in range(2):
        _match(
            spellmatch,
            source_points,
            target_points,
            source_intensities=source_intensities,
            target_intensities=source_intensities,
        )
    messages = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "Optimization did not converge" in r.getMessage()
    ]
    assert len(messages) == 2  # once per run, not per λ


# caching across iterations


def _match_iteratively(spellmatch, source_points, target_points, fresh: bool, **kwargs):
    if fresh:
        # recompute everything in every iteration
        match_graphs = spellmatch._match_graphs
        spellmatch._match_graphs = lambda *args: match_graphs(*args[:-1], {})
        match_graphs_from_points = spellmatch._match_graphs_from_points
        spellmatch._match_graphs_from_points = lambda *args: match_graphs_from_points(
            *args[:-1], {}
        )
    return spellmatch.match_points(
        "source", "target", source_points, target_points, **kwargs
    )


@pytest.mark.parametrize("transform_type", ["rigid", "similarity"])
@pytest.mark.parametrize("filter_outliers", [False, True])
@pytest.mark.parametrize("max_spatial_cdist", [None, 15.0])
def test_cache_does_not_change_results(
    points, transform_type, filter_outliers, max_spatial_cdist
):
    source_points, target_points = points
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    kwargs = {
        "source_bbox": _bbox(source_points),
        "target_bbox": _bbox(target_points),
        "source_intensities": source_intensities,
        "target_intensities": source_intensities,
        "prior_transform": EuclideanTransform(),
    }
    results = []
    for fresh in (False, True):
        spellmatch = Spellmatch(
            adj_radius=ADJ_RADIUS,
            transform_type=transform_type,
            filter_outliers=filter_outliers,
            max_spatial_cdist=max_spatial_cdist,
            degree_weight=0.3,
            intensity_weight=0.3,
            intensity_interp_lmd=0.5,
            intensity_all_cca_n_components=4,
            distance_weight=0.3,
            max_iter=4,
            scores_tol=None,
            precision="float64",
        )
        results.append(
            _match_iteratively(
                spellmatch, source_points, target_points, fresh, **kwargs
            )
        )
    (info, scores), (fresh_info, fresh_scores) = results
    assert info["iterations"] == fresh_info["iterations"]
    assert info["cycle_length"] == fresh_info["cycle_length"]
    np.testing.assert_allclose(scores.to_numpy(), fresh_scores.to_numpy(), atol=1e-12)


def _bbox(points: pd.DataFrame):
    from shapely.geometry import box

    (xmin, ymin), (xmax, ymax) = points.min(), points.max()
    return box(xmin - 5, ymin - 5, xmax + 5, ymax + 5)


def test_cache_reuses_graphs_for_rigid_transforms(points, monkeypatch):
    source_points, target_points = points
    calls = {"graph": 0, "kronecker": 0}
    from_points = SparseGraph.from_points
    build = KroneckerProductGraph.build

    def count(key, f):
        def counted(*args, **kwargs):
            calls[key] += 1
            return f(*args, **kwargs)

        return staticmethod(counted)

    monkeypatch.setattr(SparseGraph, "from_points", count("graph", from_points))
    monkeypatch.setattr(KroneckerProductGraph, "build", count("kronecker", build))
    Spellmatch(
        adj_radius=ADJ_RADIUS, filter_outliers=False, max_iter=4, scores_tol=None
    ).match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=EuclideanTransform(),
    )
    # source and target graph, product graph: built once
    assert calls == {"graph": 2, "kronecker": 1}


def test_cache_rebuilds_restricted_product_graph_for_new_candidates(
    points, monkeypatch
):
    source_points, target_points = points
    calls = []
    build = RestrictedProductGraph.build

    def counted(cell_pairs, *args, **kwargs):
        calls.append(cell_pairs)
        return build(cell_pairs, *args, **kwargs)

    monkeypatch.setattr(RestrictedProductGraph, "build", staticmethod(counted))
    Spellmatch(
        adj_radius=ADJ_RADIUS,
        filter_outliers=False,
        max_spatial_cdist=10.0,
        max_iter=4,
        scores_tol=None,
    ).match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=EuclideanTransform(),
    )
    # rebuilt only if the candidate cell pairs change
    assert 1 <= len(calls) <= 4
    for previous, current in zip(calls, calls[1:]):
        assert not np.array_equal(previous, current)


# distance-preserving transforms (graph caching)


@pytest.mark.parametrize(
    "transform1, transform2, expected",
    [
        (None, None, True),
        (None, EuclideanTransform(), True),
        (
            EuclideanTransform(rotation=0.3),
            EuclideanTransform(translation=(5, 2)),
            True,
        ),
        (None, EuclideanTransform(rotation=0.3, translation=(5, 2)), True),
        (SimilarityTransform(scale=2), EuclideanTransform(), False),
        (
            SimilarityTransform(scale=2, rotation=0.3),
            SimilarityTransform(scale=2),
            True,
        ),
        (AffineTransform(shear=0.2), EuclideanTransform(), False),
        # reflections preserve distances
        (AffineTransform(scale=(1, -1)), None, True),
        # singular linear parts
        (
            AffineTransform(scale=(0, 0)),
            AffineTransform(scale=(0, 0), translation=(1, 1)),
            True,
        ),
        (AffineTransform(scale=(0, 1)), AffineTransform(scale=(1, 0)), False),
        # projective transforms: only if equal
        (
            ProjectiveTransform(np.array([[1, 0, 0], [0, 1, 0], [1e-3, 0, 1]])),
            ProjectiveTransform(np.array([[1, 0, 0], [0, 1, 0], [1e-3, 0, 1]])),
            True,
        ),
        (
            ProjectiveTransform(np.array([[1, 0, 0], [0, 1, 0], [1e-3, 0, 1]])),
            None,
            False,
        ),
        (EuclideanTransform(dimensionality=3), None, True),
        (
            EuclideanTransform(rotation=(0.1, 0.2, 0.3), dimensionality=3),
            EuclideanTransform(translation=(1, 2, 3), dimensionality=3),
            True,
        ),
    ],
)
def test_preserves_distances(transform1, transform2, expected):
    assert _preserves_distances(transform1, transform2) == expected
    assert _preserves_distances(transform2, transform1) == expected


def test_automatic_lambda_maximizes_canonical_correlations(points, monkeypatch):
    source_points, target_points = points
    source_intensities = make_intensities(30, 8, seed=1, index=source_points.index)
    target_intensities = source_intensities + np.random.default_rng(0).normal(
        scale=0.5, size=source_intensities.shape
    )
    spellmatch = _spellmatch(
        intensity_weight=1.0,
        intensity_interp_lmd=5,
        intensity_interp_cca_n_components=4,
        intensity_all_cca_n_components=4,
    )
    # canonical correlations mean of each CCA fit
    cancor_means = []
    fit_cca = spellmatch._fit_cca

    def recording_fit_cca(n_components, x, y):
        cca, cca_x, cca_y = fit_cca(n_components, x, y)
        corr = np.corrcoef(cca_x, cca_y, rowvar=False)
        cancor_means.append(np.mean(np.diagonal(corr, offset=cca.n_components)))
        return cca, cca_x, cca_y

    monkeypatch.setattr(spellmatch, "_fit_cca", recording_fit_cca)
    info, _ = _match(
        spellmatch,
        source_points,
        target_points,
        source_intensities=source_intensities,
        target_intensities=target_intensities,
    )
    # the first CCA fit is for the all-marker intensity cross-distance
    lambda_cancor_means = cancor_means[1:]
    assert len(lambda_cancor_means) == 5
    assert len(set(np.round(lambda_cancor_means, 6))) > 1
    expected = np.linspace(0, 1, 5)[np.argmax(lambda_cancor_means)]
    assert info["lambda"] == expected
