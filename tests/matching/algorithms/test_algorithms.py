"""Shared matching algorithm behavior (iterative point set registration)."""

import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from _data import make_intensities, make_point_pair, make_points
from shapely.geometry import box
from skimage.transform import EuclideanTransform, SimilarityTransform

from spellmatch.matching.algorithms._algorithms import (
    IterativePointsMatchingAlgorithm,
    PointsMatchingAlgorithm,
    SpellmatchMatchingAlgorithmException,
)


class _RecordingMixin:
    """Records the arguments of _match_points and matches nearest neighbors."""

    def _init_recording(self) -> None:
        self.calls = []

    def _match_points(
        self,
        source_name,
        target_name,
        source_points,
        target_points,
        source_intensities,
        target_intensities,
        prior_transform,
        cache,
    ):
        self.calls.append(
            {
                "source_name": source_name,
                "target_name": target_name,
                "source_points": source_points,
                "target_points": target_points,
                "source_intensities": source_intensities,
                "target_intensities": target_intensities,
                "prior_transform": prior_transform,
            }
        )
        dists = np.linalg.norm(
            source_points.to_numpy()[:, None, :] - target_points.to_numpy()[None, :, :],
            axis=2,
        )
        scores = np.zeros_like(dists)
        scores[np.arange(len(dists)), dists.argmin(axis=1)] = 1
        return {}, xr.DataArray(
            scores,
            coords={
                source_name: source_points.index.to_numpy(),
                target_name: target_points.index.to_numpy(),
            },
        )


class _Recording(_RecordingMixin, PointsMatchingAlgorithm):
    def __init__(self, outlier_dist=None, **kwargs):
        super().__init__(
            outlier_dist=outlier_dist,
            point_feature="centroid",
            intensity_feature="intensity_mean",
            intensity_transform=kwargs.pop("intensity_transform", None),
        )
        self._init_recording()


class _IterativeRecording(_RecordingMixin, IterativePointsMatchingAlgorithm):
    def __init__(self, transforms=None, **kwargs):
        kwargs = {
            "outlier_dist": None,
            "point_feature": "centroid",
            "intensity_feature": "intensity_mean",
            "intensity_transform": None,
            "transform_type": "rigid",
            "transform_estim_type": "max_score",
            "transform_estim_k_best": None,
            "max_iter": 10,
            "scores_tol": None,
            "transform_tol": None,
            **kwargs,
        }
        super().__init__(**kwargs)
        self._init_recording()
        # scripted transform updates (instead of estimating them from the scores)
        self.transforms = list(transforms) if transforms is not None else None

    def _update_transform(self, source_points, target_points, scores):
        if self.transforms is not None:
            return self.transforms.pop(0)
        return super()._update_transform(source_points, target_points, scores)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.fixture(scope="module")
def points() -> tuple[pd.DataFrame, pd.DataFrame]:
    return make_point_pair(30)


# prior transform


def test_prior_transform_is_applied_to_the_source_points(points):
    source_points, target_points = points
    transform = EuclideanTransform(rotation=0.1, translation=(3, 4))
    algorithm = _Recording()
    algorithm.match_points(
        "source", "target", source_points, target_points, prior_transform=transform
    )
    (call,) = algorithm.calls
    assert call["prior_transform"] is transform
    np.testing.assert_allclose(
        call["source_points"].to_numpy(), transform(source_points.to_numpy())
    )
    pd.testing.assert_frame_equal(call["target_points"], target_points)


@pytest.mark.parametrize("prior_transform", [None, "estimate"])
def test_non_iterative_without_prior_transform(points, prior_transform):
    source_points, target_points = points
    algorithm = _Recording()
    algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=prior_transform,
    )
    (call,) = algorithm.calls
    assert call["prior_transform"] is None
    pd.testing.assert_frame_equal(call["source_points"], source_points)


def test_iterative_without_prior_transform_assumes_aligned_images(points):
    source_points, target_points = points
    algorithm = _IterativeRecording(max_iter=1)
    info, scores = algorithm.match_points(
        "source", "target", source_points, target_points
    )
    prior_transform = algorithm.calls[0]["prior_transform"]
    assert isinstance(prior_transform, EuclideanTransform)
    np.testing.assert_allclose(prior_transform.params, np.eye(3))
    expected_algorithm = _IterativeRecording(max_iter=1)
    expected_info, expected_scores = expected_algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=EuclideanTransform(),
    )
    assert info == expected_info
    xr.testing.assert_equal(scores, expected_scores)


def test_iterative_estimate_starts_without_transform(points):
    source_points, target_points = points
    algorithm = _IterativeRecording(max_iter=3)
    algorithm.match_points(
        "source", "target", source_points, target_points, prior_transform="estimate"
    )
    prior_transforms = [call["prior_transform"] for call in algorithm.calls]
    assert prior_transforms[0] is None
    assert all(t is not None for t in prior_transforms[1:])
    pd.testing.assert_frame_equal(algorithm.calls[0]["source_points"], source_points)


def test_iterative_uses_the_updated_transforms(points):
    source_points, target_points = points
    transforms = [EuclideanTransform(translation=(i, 0)) for i in range(1, 4)]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=3)
    algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=EuclideanTransform(),
    )
    prior_transforms = [call["prior_transform"] for call in algorithm.calls]
    assert prior_transforms[1:] == transforms[:2]


# convergence


def test_max_iter(points, caplog):
    source_points, target_points = points
    transforms = [EuclideanTransform(translation=(i, 0)) for i in range(1, 6)]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=5)
    info, _ = algorithm.match_points("source", "target", source_points, target_points)
    assert info == {"iterations": 5, "converged": False, "cycle_length": None}
    assert any("did not converge after 5 iterations" in w for w in _warnings(caplog))


@pytest.mark.parametrize(
    "translations, expected_cycle_length, expected_iterations",
    [
        # identity prior -> (1, 0) -> identity
        ([(1, 0), (0, 0)], 2, 2),
        # identity prior -> (1, 0) -> (2, 0) -> (1, 0)
        ([(1, 0), (2, 0), (1, 0)], 2, 3),
        # identity prior -> (1, 0) -> (2, 0) -> (3, 0) -> (1, 0)
        ([(1, 0), (2, 0), (3, 0), (1, 0)], 3, 4),
        # nearly equal transforms
        ([(1, 0), (2, 0), (1 + 1e-12, 0)], 2, 3),
    ],
)
def test_transform_cycles(
    points, caplog, translations, expected_cycle_length, expected_iterations
):
    source_points, target_points = points
    transforms = [EuclideanTransform(translation=t) for t in translations]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=10)
    info, _ = algorithm.match_points("source", "target", source_points, target_points)
    assert info == {
        "iterations": expected_iterations,
        "converged": False,
        "cycle_length": expected_cycle_length,
    }
    messages = _warnings(caplog)
    assert any(f"cycle of {expected_cycle_length} transforms" in w for w in messages)
    assert not any("did not converge" in w for w in messages)


@pytest.mark.parametrize("prior_transform", [None, "estimate"])
def test_unchanged_transform_converges(points, caplog, prior_transform):
    source_points, target_points = points
    translations = [(1, 0), (2, 0), (2, 0)]
    transforms = [EuclideanTransform(translation=t) for t in translations]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=10)
    info, _ = algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=prior_transform,
    )
    assert info == {"iterations": 3, "converged": True, "cycle_length": None}
    assert not _warnings(caplog)


def test_unchanged_prior_transform_converges(points):
    source_points, target_points = points
    prior_transform = EuclideanTransform(translation=(1, 0))
    transforms = [EuclideanTransform(translation=(1, 0))]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=10)
    info, _ = algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        prior_transform=prior_transform,
    )
    assert info == {"iterations": 1, "converged": True, "cycle_length": None}


def test_no_cycle_for_slightly_different_transforms(points):
    source_points, target_points = points
    translations = [(1, 0), (2, 0), (1 + 1e-6, 0)]
    transforms = [EuclideanTransform(translation=t) for t in translations]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=3)
    info, _ = algorithm.match_points("source", "target", source_points, target_points)
    assert info["cycle_length"] is None


def test_estimated_prior_transform_is_not_part_of_a_cycle(points):
    # prior_transform="estimate": no transform in the first iteration
    source_points, target_points = points
    translations = [(1, 0), (2, 0), (1, 0)]
    transforms = [EuclideanTransform(translation=t) for t in translations]
    algorithm = _IterativeRecording(transforms=transforms, max_iter=10)
    info, _ = algorithm.match_points(
        "source", "target", source_points, target_points, prior_transform="estimate"
    )
    assert info["cycle_length"] == 2
    assert info["iterations"] == 3


def test_relative_scores_tol(points):
    source_points = points[0]
    algorithm = _IterativeRecording(scores_tol=0.1)
    rng = np.random.default_rng(0)
    scores = xr.DataArray(rng.uniform(size=(5, 5)))
    for scale in (1e-3, 1.0, 1e3):
        # relative change of 5% and 20%
        for change, expected in ((0.05, True), (0.2, False)):
            assert (
                algorithm._check_convergence(
                    source_points,
                    scale * scores,
                    scale * scores * (1 + change),
                    None,
                    None,
                )
                == expected
            )


def test_scores_tol_without_last_scores(points):
    algorithm = _IterativeRecording(scores_tol=0.1)
    scores = xr.DataArray(np.ones((5, 5)))
    assert not algorithm._check_convergence(points[0], None, scores, None, None)


def test_scores_tol_with_zero_scores(points):
    algorithm = _IterativeRecording(scores_tol=0.1)
    scores = xr.DataArray(np.zeros((5, 5)))
    assert algorithm._check_convergence(points[0], scores, scores, None, None)


def test_transform_tol_is_the_largest_cell_displacement():
    algorithm = _IterativeRecording(transform_tol=0.5)
    # a cell at a distance of 100 from the rotation center
    source_points = pd.DataFrame({"x": [0.0, 100.0], "y": [0.0, 0.0]})
    current = EuclideanTransform()
    for rotation, expected in ((0.004, True), (0.006, False)):
        updated = EuclideanTransform(rotation=rotation)
        assert (
            algorithm._check_convergence(source_points, None, None, current, updated)
            == expected
        )
    for translation, expected in (((0.3, 0.3), True), ((0.4, 0.4), False)):
        updated = EuclideanTransform(translation=translation)
        assert (
            algorithm._check_convergence(source_points, None, None, current, updated)
            == expected
        )


def test_transform_tol_without_transform(points):
    algorithm = _IterativeRecording(transform_tol=0.5)
    updated = EuclideanTransform()
    assert not algorithm._check_convergence(points[0], None, None, None, updated)


def test_converges(points):
    source_points, target_points = points
    algorithm = _IterativeRecording(transform_tol=1e-6, max_iter=20)
    info, _ = algorithm.match_points("source", "target", source_points, target_points)
    assert info["converged"]
    assert info["cycle_length"] is None
    assert info["iterations"] < 20


# transform estimation


def _scores(data) -> xr.DataArray:
    data = np.asarray(data, dtype=float)
    return xr.DataArray(data, dims=("source", "target"))


def test_transform_estimation_recovers_transform():
    source_points = make_points(20)
    transform = EuclideanTransform(rotation=0.2, translation=(5, -3))
    target_points = source_points.copy()
    target_points[:] = transform(source_points.to_numpy())
    algorithm = _IterativeRecording()
    updated = algorithm._update_transform(
        source_points, target_points, _scores(np.eye(20))
    )
    np.testing.assert_allclose(updated.params, transform.params, atol=1e-9)


@pytest.mark.parametrize("transform_estim_type", ["max_score", "max_margin"])
def test_transform_estimation_uses_the_best_cells(transform_estim_type):
    source_points = make_points(20)
    transform = EuclideanTransform(rotation=0.2, translation=(5, -3))
    target_points = source_points.copy()
    target_points[:] = transform(source_points.to_numpy())
    # the 5 best cells are matched correctly, the others to a wrong target cell
    scores = np.zeros((20, 20))
    scores[np.arange(5), np.arange(5)] = 1.0
    scores[np.arange(5, 20), (np.arange(5, 20) + 1) % 20] = 0.5
    if transform_estim_type == "max_margin":
        # wrong cells: larger scores, but small margins
        scores[np.arange(5, 20), (np.arange(5, 20) + 1) % 20] = 2.0
        scores[np.arange(5, 20), (np.arange(5, 20) + 2) % 20] = 1.9
    algorithm = _IterativeRecording(
        transform_estim_type=transform_estim_type, transform_estim_k_best=5
    )
    updated = algorithm._update_transform(source_points, target_points, _scores(scores))
    np.testing.assert_allclose(updated.params, transform.params, atol=1e-9)


@pytest.mark.parametrize("transform_estim_type", ["max_score", "max_margin"])
def test_transform_estimation_with_more_best_cells_than_cells(transform_estim_type):
    source_points = make_points(5)
    algorithm = _IterativeRecording(
        transform_estim_type=transform_estim_type, transform_estim_k_best=50
    )
    updated = algorithm._update_transform(
        source_points, source_points, _scores(np.eye(5))
    )
    np.testing.assert_allclose(updated.params, np.eye(3), atol=1e-9)


def test_transform_estimation_with_a_single_target_cell():
    source_points = make_points(5)
    target_points = make_points(1)
    algorithm = _IterativeRecording(
        transform_estim_type="max_margin", transform_estim_k_best=3
    )
    # estimation from a single point pair is underdetermined, but must not crash
    algorithm._update_transform(source_points, target_points, _scores(np.ones((5, 1))))


def test_transform_estimation_ignores_cells_without_scores():
    source_points = make_points(20)
    transform = EuclideanTransform(rotation=0.2, translation=(5, -3))
    target_points = source_points.copy()
    target_points[:] = transform(source_points.to_numpy())
    scores = np.zeros((20, 20))
    scores[np.arange(4), np.arange(4)] = 1.0
    algorithm = _IterativeRecording(transform_estim_k_best=10)
    updated = algorithm._update_transform(source_points, target_points, _scores(scores))
    np.testing.assert_allclose(updated.params, transform.params, atol=1e-9)


def test_transform_estimation_without_scores_stops(points, caplog):
    source_points, target_points = points
    algorithm = _IterativeRecording()
    assert (
        algorithm._update_transform(
            source_points, target_points, _scores(np.zeros((30, 30)))
        )
        is None
    )
    assert any("no cells with positive scores" in w for w in _warnings(caplog))


def test_failed_transform_estimation_stops(caplog):
    # all source cells at the same location: transform not estimable
    source_points = pd.DataFrame({"x": np.zeros(5), "y": np.zeros(5)})
    target_points = make_points(5)
    algorithm = _IterativeRecording(transform_type="similarity", max_iter=10)
    info, _ = algorithm.match_points("source", "target", source_points, target_points)
    assert info["iterations"] == 1
    assert not info["converged"]
    assert any("Failed to estimate transform" in w for w in _warnings(caplog))


def test_transform_type(points):
    source_points, target_points = points
    algorithm = _IterativeRecording(transform_type="similarity", max_iter=2)
    algorithm.match_points("source", "target", source_points, target_points)
    assert isinstance(algorithm.calls[0]["prior_transform"], SimilarityTransform)
    assert isinstance(algorithm.calls[1]["prior_transform"], SimilarityTransform)


# outlier filtering


def _bbox(points: pd.DataFrame):
    (xmin, ymin), (xmax, ymax) = points.min(), points.max()
    return box(xmin, ymin, xmax, ymax)


def test_outlier_filtering_requires_bounding_boxes(points):
    with pytest.raises(SpellmatchMatchingAlgorithmException):
        _Recording(outlier_dist=1.0).match_points("source", "target", *points)


def test_outlier_filtering(points, caplog):
    source_points, target_points = points
    # translated target: cells outside the overlap of the bounding boxes
    target_points = target_points + [60, 0]
    algorithm = _Recording(outlier_dist=5.0)
    _, scores = algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        source_bbox=_bbox(source_points),
        target_bbox=_bbox(target_points),
    )
    (call,) = algorithm.calls
    target_bbox = _bbox(target_points).buffer(5.0)
    source_bbox = _bbox(source_points).buffer(5.0)
    expected_source = [
        label
        for label, (x, y) in source_points.iterrows()
        if target_bbox.contains(box(x, y, x, y))
    ]
    expected_target = [
        label
        for label, (x, y) in target_points.iterrows()
        if source_bbox.contains(box(x, y, x, y))
    ]
    assert list(call["source_points"].index) == expected_source
    assert list(call["target_points"].index) == expected_target
    # restored scores of all cells, zero for filtered cells
    assert scores.shape == (30, 30)
    np.testing.assert_array_equal(scores.coords["source"], source_points.index)
    np.testing.assert_array_equal(scores.coords["target"], target_points.index)
    filtered = ~source_points.index.isin(expected_source)
    assert (scores.to_numpy()[filtered, :] == 0).all()
    assert len([w for w in _warnings(caplog) if "Outlier filtering excluded" in w]) == 2


def test_outlier_filtering_uses_the_transformed_bounding_box(points, caplog):
    source_points, target_points = points
    transform = EuclideanTransform(translation=(60, 0))
    target_points = target_points + [60, 0]
    algorithm = _Recording(outlier_dist=5.0)
    algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        source_bbox=_bbox(source_points),
        target_bbox=_bbox(target_points),
        prior_transform=transform,
    )
    (call,) = algorithm.calls
    assert len(call["source_points"]) > 25
    assert len(call["target_points"]) > 25
    assert not any("Outlier filtering excluded" in w for w in _warnings(caplog))


def test_outlier_filtering_restores_score_dtype(points):
    source_points, target_points = points

    class _Float32(_Recording):
        def _match_points(self, *args):
            info, scores = super()._match_points(*args)
            return info, scores.astype(np.float32)

    _, scores = _Float32(outlier_dist=5.0).match_points(
        "source",
        "target",
        source_points,
        target_points,
        source_bbox=_bbox(source_points),
        target_bbox=_bbox(target_points),
    )
    assert scores.dtype == np.float32


# names and intensities


def test_identical_names(points, caplog):
    algorithm = _Recording()
    _, scores = algorithm.match_points("image", "image", *points)
    assert scores.dims == ("image (source)", "image (target)")
    assert any("same name" in w for w in _warnings(caplog))


def test_intensities_are_aligned_by_label(points):
    source_points, target_points = points
    source_intensities = make_intensities(30, 3, seed=1, index=source_points.index)
    target_intensities = make_intensities(30, 3, seed=2, index=target_points.index)
    algorithm = _Recording()
    algorithm.match_points(
        "source",
        "target",
        source_points,
        target_points,
        source_intensities=source_intensities.iloc[::-1],
        target_intensities=target_intensities.sample(frac=1, random_state=0),
    )
    (call,) = algorithm.calls
    pd.testing.assert_frame_equal(call["source_intensities"], source_intensities)
    pd.testing.assert_frame_equal(call["target_intensities"], target_intensities)


def test_missing_intensities_raise(points):
    source_points, target_points = points
    intensities = make_intensities(30, 3, index=source_points.index)
    with pytest.raises(SpellmatchMatchingAlgorithmException, match="Missing source"):
        _Recording().match_points(
            "source",
            "target",
            source_points,
            target_points,
            source_intensities=intensities.iloc[1:],
            target_intensities=intensities,
        )


def test_intensity_transform_by_name():
    algorithm = _Recording(intensity_transform="numpy.arcsinh")
    assert algorithm.intensity_transform is np.arcsinh
    with pytest.raises(SpellmatchMatchingAlgorithmException):
        _Recording(intensity_transform="numpy.does_not_exist")


# masks


def test_match_masks():
    source_mask = np.zeros((20, 30), dtype=np.uint16)
    source_mask[2:5, 3:6] = 1
    source_mask[10:14, 20:25] = 7
    target_mask = np.zeros((20, 30), dtype=np.uint16)
    target_mask[3:6, 3:6] = 2
    img = np.stack([source_mask * 1.0, np.ones((20, 30))])
    algorithm = _Recording(outlier_dist=1.0)
    _, scores = algorithm.match_masks(
        xr.DataArray(source_mask, dims=("y", "x"), name="source"),
        xr.DataArray(target_mask, dims=("y", "x"), name="target"),
        source_img=xr.DataArray(img, coords={"c": ["a", "b"]}, dims=("c", "y", "x")),
    )
    (call,) = algorithm.calls
    np.testing.assert_allclose(
        call["source_points"].loc[[1, 7]].to_numpy(), [[-10.5, -6.5], [7.5, 2.0]]
    )
    np.testing.assert_allclose(
        call["source_intensities"].to_numpy(), [[1.0, 1.0], [7.0, 1.0]]
    )
    assert call["target_intensities"] is None
    assert scores.dims == ("source", "target")
    assert scores.shape == (2, 1)
