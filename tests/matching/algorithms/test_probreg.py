"""Regression tests for the point set registration algorithms adapted from probreg.

Only behavior that changed compared to probreg 0.3.8 is tested.
"""

import logging

import numpy as np
import pandas as pd
import pytest
from _data import make_point_pair
from scipy.optimize import approx_fprime
from scipy.spatial.transform import Rotation

from spellmatch.matching.algorithms.probreg import _probreg
from spellmatch.matching.algorithms.probreg._vendor import (
    bcpd,
    cpd,
    kernels,
    l2dist_regs,
)
from spellmatch.plugins import plugin_manager


def _algorithm_type(name: str):
    (algorithm_type,) = plugin_manager.hook.spellmatch_get_mask_matching_algorithm(
        name=name
    )
    return algorithm_type


def _partially_overlapping_points(
    n: int, seed: int = 0, scale: float = 1.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # cell spacing ~24 um, rotation 4 degrees, translation (18, -12) um, noise 1.5 um,
    # 10% of the cells missing in each point set
    source_points, target_points = make_point_pair(
        n, seed=seed, rotation_deg=4.0, translation=(6.0, -4.0), noise=0.5
    )
    rng = np.random.default_rng(seed + 10)
    source_points = 3 * scale * source_points[rng.random(n) < 0.9]
    target_points = 3 * scale * target_points[rng.random(n) < 0.9]
    return source_points, target_points


def _fraction_correct(scores, source_points, target_points) -> float:
    rows, cols = np.nonzero(scores.to_numpy())
    correct = np.sum(
        scores.coords["source"].to_numpy()[rows]
        == scores.coords["target"].to_numpy()[cols]
    )
    return correct / len(source_points.index.intersection(target_points.index))


# registration of 2D point sets without a prior transform (probreg: 3D only for CPD
# and rigid GMMReg/SVR, TPS-SVR diverged, BCPD failed for partial overlap, GMMReg/SVR
# did not anneal, non-rigid CPD did not deform unnormalized point sets)


@pytest.mark.parametrize(
    "name, n",
    [
        ("rigid_cpd", 100),
        ("affine_cpd", 100),
        ("nonrigid_cpd", 100),
        ("combined_bcpd", 100),
        ("rigid_gmmreg", 100),
        ("tps_gmmreg", 60),
        ("rigid_svr", 100),
        ("tps_svr", 100),
    ],
)
def test_registration(name, n):
    source_points, target_points = _partially_overlapping_points(n)
    _, scores = _algorithm_type(name)(max_dist=5).match_points(
        "source", "target", source_points, target_points
    )
    assert _fraction_correct(scores, source_points, target_points) >= 0.8


@pytest.mark.parametrize(
    "name",
    [
        "rigid_cpd",
        "affine_cpd",
        "nonrigid_cpd",
        "combined_bcpd",
        "rigid_gmmreg",
        "tps_gmmreg",
        "rigid_svr",
        "tps_svr",
    ],
)
def test_registration_is_independent_of_the_coordinate_unit(name):
    # parameters in the unit of the cell coordinates are scaled accordingly
    algorithm_type = _algorithm_type(name)
    kwargs = {"max_dist": 5}
    scaled_kwargs = {"max_dist": 5 * 1000}
    if name.endswith(("_gmmreg", "_svr")):
        kwargs["min_sigma"] = 10
        scaled_kwargs["min_sigma"] = 10 * 1000
    source_points, target_points = _partially_overlapping_points(40)
    scaled_source_points, scaled_target_points = _partially_overlapping_points(
        40, scale=1000
    )
    _, scores = algorithm_type(**kwargs).match_points(
        "source", "target", source_points, target_points
    )
    _, scaled_scores = algorithm_type(**scaled_kwargs).match_points(
        "source", "target", scaled_source_points, scaled_target_points
    )
    np.testing.assert_array_equal(scores.to_numpy(), scaled_scores.to_numpy())


# annealing (GMMReg, SVR)


def _record_sigmas(monkeypatch) -> list[float]:
    # sigma of each iteration
    sigmas = []
    compute_l2_dist = l2dist_regs.compute_l2_dist

    def recording_compute_l2_dist(*args):
        sigma = args[-1]
        if not sigmas or sigmas[-1] != sigma:
            sigmas.append(sigma)
        return compute_l2_dist(*args)

    monkeypatch.setattr(l2dist_regs, "compute_l2_dist", recording_compute_l2_dist)
    return sigmas


@pytest.mark.parametrize("name", ["rigid_gmmreg", "rigid_svr"])
@pytest.mark.parametrize("min_sigma", [5.0, 10.0, 20.0])
def test_annealing_to_min_sigma(monkeypatch, name, min_sigma):
    source_points, target_points = _partially_overlapping_points(100)
    sigmas = _record_sigmas(monkeypatch)
    _algorithm_type(name)(min_sigma=min_sigma).match_points(
        "source", "target", source_points, target_points
    )
    _, scale = _probreg._get_normalization(
        source_points.to_numpy(), target_points.to_numpy()
    )
    # the last iteration is the first one with sigma <= min_sigma
    assert len(sigmas) > 1
    assert sigmas[-1] * scale <= min_sigma < sigmas[-2] * scale
    np.testing.assert_allclose(np.diff(np.log(sigmas)), np.log(0.9))


@pytest.mark.parametrize("name", ["rigid_gmmreg", "rigid_svr"])
def test_annealing_without_min_sigma(monkeypatch, name):
    source_points, target_points = _partially_overlapping_points(100)
    sigmas = _record_sigmas(monkeypatch)
    _algorithm_type(name)(min_sigma=None, maxiter=3, tol=0).match_points(
        "source", "target", source_points, target_points
    )
    assert len(sigmas) == 3


def test_annealing_is_limited_by_maxiter(monkeypatch):
    source_points, target_points = _partially_overlapping_points(100)
    sigmas = _record_sigmas(monkeypatch)
    _algorithm_type("rigid_gmmreg")(min_sigma=1e-3, maxiter=4).match_points(
        "source", "target", source_points, target_points
    )
    assert len(sigmas) == 4


def test_svr_kernel_scale_follows_sigma():
    rng = np.random.default_rng(0)
    source = rng.normal(size=(50, 2))
    registration = l2dist_regs.RigidSVR(source)
    feature_gen = registration._feature_gen
    for _ in range(5):
        # kernel exp(-gamma |x - y|^2) with gamma = 1 / (2 sigma^2)
        assert feature_gen._sigma == pytest.approx(registration._sigma)
        assert feature_gen._gamma == pytest.approx(1 / (2 * registration._sigma**2))
        registration._annealing()
        feature_gen.annealing()


# rigid CPD without scale estimation


def test_rigid_cpd_without_scale_estimation():
    # partial overlap, fixed scale: probreg overestimated sigma2 (RMSE ~4.9 here)
    rng = np.random.default_rng(0)
    source = rng.uniform(0, 500, (1000, 2))
    angle = np.deg2rad(4.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    target = source @ rotation.T + 10.0 + rng.normal(scale=1.0, size=source.shape)
    source_keep, target_keep = rng.random(1000) > 0.2, rng.random(1000) > 0.2
    result = cpd.RigidCPD(source[source_keep], update_scale=False).registration(
        target[target_keep], w=0.25, maxiter=500, tol=1e-6
    )
    transformed = result.transformation.transform(source[source_keep])
    expected = source[source_keep] @ rotation.T + 10.0
    rmse = np.sqrt(np.mean(np.sum((transformed - expected) ** 2, axis=1)))
    assert rmse < 0.5


# 3D point sets


def _points_3d(n: int = 150, keep: float = 1.0, seed: int = 0, dim: int = 3):
    rng = np.random.default_rng(seed)
    source = rng.uniform(-1, 1, (n, dim))
    if dim == 3:
        rotation = Rotation.from_euler("xyz", [3, -2, 4], degrees=True).as_matrix()
    else:
        rotation = Rotation.from_euler("z", 4, degrees=True).as_matrix()[:2, :2]
    target = source @ rotation.T + np.array([0.05, -0.02, 0.03])[:dim]
    source_keep = rng.random(n) < keep
    target_keep = rng.random(n) < keep
    return source, target, source_keep, target_keep


@pytest.mark.parametrize(
    "registration",
    [
        lambda s, t: cpd.RigidCPD(s).registration(t).transformation,
        lambda s, t: cpd.AffineCPD(s).registration(t).transformation,
        lambda s, t: bcpd.CombinedBCPD(s, lmd=50).registration(t),
        lambda s, t: l2dist_regs.RigidGMMReg(s).registration(t, maxiter=5),
        lambda s, t: l2dist_regs.RigidSVR(s).registration(t),
    ],
    ids=["rigid_cpd", "affine_cpd", "combined_bcpd", "rigid_gmmreg", "rigid_svr"],
)
def test_3d_registration(registration):
    source, target, _, _ = _points_3d()
    transformation = registration(source, target)
    errors = np.linalg.norm(transformation.transform(source) - target, axis=1)
    assert np.median(errors) < 0.02


@pytest.mark.parametrize("dim", [2, 3])
def test_bcpd_partial_overlap(dim):
    source, target, source_keep, target_keep = _points_3d(keep=0.9, seed=1, dim=dim)
    transformation = bcpd.CombinedBCPD(source[source_keep], lmd=50).registration(
        target[target_keep], w=0.1
    )
    transformed = transformation.transform(source[source_keep])
    assert np.all(np.isfinite(transformed))
    errors = np.linalg.norm(transformed - target[source_keep], axis=1)
    assert np.median(errors) < 0.02


# gradients


def test_quaternion_rotation():
    q = np.random.default_rng(0).normal(size=4)
    expected = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    np.testing.assert_allclose(kernels.quat2mat(q), expected, atol=1e-12)
    numeric = np.stack(
        [
            approx_fprime(q, lambda qq: kernels.quat2mat(qq)[i, j], 1e-7)
            for i in range(3)
            for j in range(3)
        ],
        axis=1,
    ).reshape(4, 3, 3)
    np.testing.assert_allclose(kernels.diff_rot_from_quaternion(q), numeric, atol=1e-5)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("cost_function_type", ["rigid", "tps"])
def test_l2_cost_function_gradients(dim, cost_function_type):
    rng = np.random.default_rng(0)
    if cost_function_type == "rigid":
        cost_function = l2dist_regs.RigidCostFunction(dim)
    else:
        cost_function = l2dist_regs.TPSCostFunction(rng.normal(size=(8, dim)))
    args = (
        rng.normal(size=(15, dim)),
        rng.random(15),
        rng.normal(size=(12, dim)),
        rng.random(12),
        0.8,
    )
    theta = cost_function.initial() + rng.normal(
        scale=0.1, size=cost_function.initial().shape
    )
    numeric = approx_fprime(theta, lambda t: cost_function(t, *args)[0], 1e-6)
    np.testing.assert_allclose(
        cost_function(theta, *args)[1], numeric, rtol=1e-4, atol=1e-6
    )


# GMMReg


def test_gmmreg_is_reproducible():
    source_points, target_points = _partially_overlapping_points(60)
    results = [
        _algorithm_type("rigid_gmmreg")(max_dist=5).match_points(
            "source", "target", source_points, target_points
        )[1]
        for _ in range(2)
    ]
    np.testing.assert_array_equal(results[0].to_numpy(), results[1].to_numpy())


def test_gmmreg_with_fewer_target_points_than_gmm_components():
    source_points, target_points = _partially_overlapping_points(100)
    _algorithm_type("rigid_gmmreg")(n_gmm_components=50).match_points(
        "source", "target", source_points, target_points.iloc[:20]
    )


# removed algorithms and optional CUDA


@pytest.mark.parametrize(
    "name", ["rigid_filterreg", "deformable_kinematic_filterreg", "gmmtree"]
)
def test_removed_algorithms(name):
    assert plugin_manager.hook.spellmatch_get_mask_matching_algorithm(name=name) == []


def test_cuda_is_unavailable_without_cuda_runtime(monkeypatch, caplog):
    class _Runtime:
        @staticmethod
        def getDeviceCount():
            raise RuntimeError("CUDA driver version is insufficient")

    class _CuPy:
        class cuda:
            runtime = _Runtime

    monkeypatch.setattr(_probreg, "cp", _CuPy)
    with caplog.at_level(logging.DEBUG):
        assert not _probreg._cuda_available()
    monkeypatch.setattr(_probreg, "cp", None)
    assert not _probreg._cuda_available()
