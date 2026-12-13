import warnings

import numpy as np
import pandas as pd
import pytest
from _data import make_point_pair, make_points
from shapely.geometry import box
from skimage.transform import EuclideanTransform, SimilarityTransform

from spellmatch.matching.algorithms.icp import IterativeClosestPoints, _relative_change


def _match(icp, source_points, target_points, **kwargs):
    return icp.match_points("source", "target", source_points, target_points, **kwargs)


def _assignment(scores) -> np.ndarray:
    # matched target cell of each source cell (-1: none)
    data = scores.to_numpy()
    return np.where(data.max(axis=1) > 0, data.argmax(axis=1), -1)


@pytest.mark.parametrize("noise", [0.0, 0.5])
def test_recovers_rigid_transform(noise):
    source_points, target_points = make_point_pair(
        50, rotation_deg=3.0, translation=(2.0, -1.0), noise=noise
    )
    icp = IterativeClosestPoints(filter_outliers=False)
    info, scores = _match(icp, source_points, target_points)
    assert info["converged"]
    assert info["cycle_length"] is None
    np.testing.assert_array_equal(_assignment(scores), np.arange(50))
    assert set(np.unique(scores.to_numpy())) == {0.0, 1.0}


def test_recovers_similarity_transform():
    source_points = make_points(50)
    transform = SimilarityTransform(scale=1.05, rotation=0.05, translation=(2, -1))
    target_points = source_points.copy()
    target_points[:] = transform(source_points.to_numpy())
    icp = IterativeClosestPoints(transform_type="similarity", filter_outliers=False)
    info, scores = _match(icp, source_points, target_points)
    assert info["converged"]
    np.testing.assert_array_equal(_assignment(scores), np.arange(50))


def test_3d():
    source_points = make_points(50, ndim=3)
    transform = EuclideanTransform(
        rotation=(0.03, 0.02, 0.01), translation=(1, 2, -1), dimensionality=3
    )
    target_points = source_points.copy()
    target_points[:] = transform(source_points.to_numpy())
    icp = IterativeClosestPoints(filter_outliers=False)
    info, scores = _match(icp, source_points, target_points)
    assert info["converged"]
    np.testing.assert_array_equal(_assignment(scores), np.arange(50))


def test_prior_transform():
    source_points, target_points = make_point_pair(50, noise=0.0)
    # far off without the prior transform
    target_points = target_points + [500, 0]
    icp = IterativeClosestPoints(filter_outliers=False)
    _, scores = _match(
        icp,
        source_points,
        target_points,
        prior_transform=EuclideanTransform(translation=(500, 0)),
    )
    np.testing.assert_array_equal(_assignment(scores), np.arange(50))


@pytest.mark.parametrize("prior_transform", ["estimate", EuclideanTransform()])
def test_without_prior_transform(prior_transform):
    # ICP starts from the original points in either case
    source_points, target_points = make_point_pair(50)
    expected_info, expected_scores = _match(
        IterativeClosestPoints(filter_outliers=False), source_points, target_points
    )
    info, scores = _match(
        IterativeClosestPoints(filter_outliers=False),
        source_points,
        target_points,
        prior_transform=prior_transform,
    )
    assert info == expected_info
    np.testing.assert_array_equal(scores.to_numpy(), expected_scores.to_numpy())


def test_max_dist():
    source_points, target_points = make_point_pair(50, noise=0.0)
    # far away source cell
    source_points.iloc[0] = [1000.0, 1000.0]
    icp = IterativeClosestPoints(filter_outliers=False, max_dist=10.0)
    _, scores = _match(icp, source_points, target_points)
    assignment = _assignment(scores)
    assert assignment[0] == -1
    np.testing.assert_array_equal(assignment[1:], np.arange(1, 50))


def test_filter_outliers():
    source_points, target_points = make_point_pair(50, noise=0.0)
    (xmin, ymin), (xmax, ymax) = source_points.min(), source_points.max()
    source_bbox = box(xmin, ymin, xmax, ymax)
    (xmin, ymin), (xmax, ymax) = target_points.min(), target_points.max()
    target_bbox = box(xmin, ymin, xmax, ymax)
    icp = IterativeClosestPoints(max_dist=10.0)
    _, scores = _match(
        icp,
        source_points,
        target_points,
        source_bbox=source_bbox,
        target_bbox=target_bbox,
    )
    assert scores.shape == (50, 50)
    np.testing.assert_array_equal(_assignment(scores), np.arange(50))


def test_stops_once_the_assignment_is_stable():
    # default scores_tol: stop when the scores (assignments) no longer change
    source_points, target_points = make_point_pair(50)
    info, _ = _match(
        IterativeClosestPoints(filter_outliers=False), source_points, target_points
    )
    assert info["converged"]
    assert info["iterations"] < 10


def test_min_change():
    source_points, target_points = make_point_pair(50)
    icp = IterativeClosestPoints(
        filter_outliers=False, scores_tol=None, min_change=1e-3, max_iter=50
    )
    info, _ = _match(icp, source_points, target_points)
    assert info["converged"]
    assert info["iterations"] < 50
    # repeated runs start from scratch
    info2, _ = _match(icp, source_points, target_points)
    assert info2 == info


def test_min_change_is_reset_between_runs():
    # large min_change: converged as soon as two iterations can be compared, unless
    # the distances of the previous run are compared
    source_points, target_points = make_point_pair(50)
    icp = IterativeClosestPoints(
        filter_outliers=False, scores_tol=None, min_change=10.0
    )
    info1, _ = _match(icp, source_points, target_points)
    info2, _ = _match(icp, source_points, target_points)
    assert info1["iterations"] == info2["iterations"] == 2


def test_min_change_with_constant_distances():
    # all matched cells at the same distance (perfectly shifted): the relative change
    # of the standard deviation (zero) divided by zero
    x, y = np.meshgrid(np.arange(0.0, 100.0, 20.0), np.arange(0.0, 100.0, 20.0))
    source_points = pd.DataFrame({"x": x.ravel(), "y": y.ravel()})
    target_points = source_points + [3.0, 4.0]  # all distances are 5
    icp = IterativeClosestPoints(filter_outliers=False, min_change=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        info, scores = _match(icp, source_points, target_points)
    assert info["converged"]
    np.testing.assert_array_equal(_assignment(scores), np.arange(25))


def test_relative_change():
    assert _relative_change(3.0, 2.0) == 0.5
    assert _relative_change(1.0, 2.0) == 0.5
    assert _relative_change(0.0, 0.0) == 0.0
    assert _relative_change(1.0, 0.0) == float("inf")


def test_transform_tol():
    source_points, target_points = make_point_pair(50)
    icp = IterativeClosestPoints(
        filter_outliers=False, scores_tol=None, transform_tol=1e-6, max_iter=50
    )
    info, _ = _match(icp, source_points, target_points)
    assert info["converged"]
    assert info["iterations"] < 50


def test_scores_coords():
    source_points, target_points = make_point_pair(20)
    target_points.index = pd.Index(np.arange(101, 121), name="cell")
    _, scores = _match(
        IterativeClosestPoints(filter_outliers=False), source_points, target_points
    )
    assert scores.dims == ("source", "target")
    np.testing.assert_array_equal(scores.coords["source"], source_points.index)
    np.testing.assert_array_equal(scores.coords["target"], target_points.index)
