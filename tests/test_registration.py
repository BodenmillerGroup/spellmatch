import logging

import cv2
import numpy as np
import pytest
import SimpleITK as sitk
import xarray as xr
from scipy.ndimage import gaussian_filter
from skimage.transform import (
    AffineTransform,
    EuclideanTransform,
    ProjectiveTransform,
    SimilarityTransform,
)

from spellmatch.registration._registration import get_min_point_pairs
from spellmatch.registration.feature_based import register_image_features
from spellmatch.registration.intensity_based import register_image_intensities
from spellmatch.registration.intensity_based.sitk_metrics import (
    MattesMutualInformationSITKMetric,
)
from spellmatch.registration.intensity_based.sitk_optimizers import (
    RegularStepGradientDescentSITKOptimizer,
)
from spellmatch.utils import compute_points

# anisotropic pixel size (y, x) in the order of the image dimensions
SCALE = (2.0, 0.5)
POINTS = np.array([[0.0, 0.0], [30.0, -20.0], [-40.0, 50.0]])


def _images(dx: int, dy: int, sigma: float = 6.0) -> tuple[xr.DataArray, ...]:
    """Two non-square crops of a texture, offset by (dx, dy) pixels.

    The content at source pixel (row, col) is at target pixel (row + dy, col + dx),
    i.e. the transform in physical units is a translation by (dx * sx, dy * sy).
    """
    rng = np.random.default_rng(0)
    texture = gaussian_filter(rng.normal(size=(200, 260)), sigma)
    source_img = texture[50:150, 50:210]
    target_img = texture[50 - dy : 150 - dy, 50 - dx : 210 - dx]
    return tuple(
        xr.DataArray(img, dims=("y", "x"), attrs={"scale": SCALE})
        for img in (source_img, target_img)
    )


def _expected_translation(dx: int, dy: int) -> np.ndarray:
    return np.array([dx * SCALE[1], dy * SCALE[0]])


def test_get_min_point_pairs():
    assert get_min_point_pairs(EuclideanTransform) == 2
    assert get_min_point_pairs(SimilarityTransform) == 2
    assert get_min_point_pairs(AffineTransform) == 3
    assert get_min_point_pairs(ProjectiveTransform) == 4


# feature-based registration (keypoints are (x, y) pixel coordinates)


@pytest.mark.parametrize("dx, dy", [(8, 4), (0, 6), (10, 0)])
def test_register_image_features(dx, dy):
    source_img, target_img = _images(dx, dy, sigma=3.0)
    transform = register_image_features(source_img, target_img, cv2.SIFT_create())
    np.testing.assert_allclose(
        transform(POINTS) - POINTS,
        np.tile(_expected_translation(dx, dy), (len(POINTS), 1)),
        atol=0.1,
    )


@pytest.mark.parametrize("scale", [0.05, 1.0, 20.0])
def test_register_image_features_is_independent_of_the_pixel_size(scale):
    # the RANSAC reprojection threshold was applied in physical units
    source_img, target_img = _images(12, 7, sigma=3.0)
    for img in (source_img, target_img):
        img.attrs["scale"] = (scale, scale)
    cv2.setRNGSeed(0)
    transform = register_image_features(source_img, target_img, cv2.ORB_create())
    points = scale * POINTS
    np.testing.assert_allclose(
        (transform(points) - points) / scale,
        np.tile([12.0, 7.0], (len(POINTS), 1)),
        atol=1.0,
    )


def test_register_image_features_without_features(caplog):
    img = xr.DataArray(np.zeros((100, 160)), dims=("y", "x"))
    img[0, 0] = 1  # not constant (intensity normalization)
    with caplog.at_level(logging.WARNING):
        assert register_image_features(img, img, cv2.SIFT_create()) is None
    assert any("no features detected" in r.getMessage() for r in caplog.records)


def test_register_image_features_with_too_few_matches(caplog):
    source_img, target_img = _images(8, 4, sigma=3.0)
    with caplog.at_level(logging.WARNING):
        transform = register_image_features(
            source_img, target_img, cv2.SIFT_create(), keep_matches_frac=1e-3
        )
    assert transform is None
    assert any("at least 4 required" in r.getMessage() for r in caplog.records)


def test_register_image_features_3d_is_not_supported():
    img = xr.DataArray(np.zeros((2, 10, 10)), dims=("c", "y", "x"))
    with pytest.raises(NotImplementedError):
        register_image_features(img, img, cv2.SIFT_create())


# intensity-based registration


def _register_image_intensities(source_img, target_img, sampling_seed=None, **kwargs):
    metric = MattesMutualInformationSITKMetric(
        sampling_percentage=0.3, sampling_strategy="RANDOM"
    )
    if sampling_seed is not None:
        metric.sampling_seed = sampling_seed
    optimizer = RegularStepGradientDescentSITKOptimizer(
        lr=1.0, min_step=1e-6, num_iter=500, scales="from_physical_shift"
    )
    kwargs = {"sitk_transform_type": sitk.Euler2DTransform, **kwargs}
    return register_image_intensities(
        source_img, target_img, metric, optimizer, **kwargs
    )


@pytest.mark.parametrize("dx, dy", [(8, 4), (3, 2)])
def test_register_image_intensities(dx, dy):
    source_img, target_img = _images(dx, dy)
    transform = _register_image_intensities(source_img, target_img)
    np.testing.assert_allclose(
        transform(POINTS) - POINTS,
        np.tile(_expected_translation(dx, dy), (len(POINTS), 1)),
        atol=0.1,
    )


@pytest.mark.parametrize(
    "sitk_transform_type",
    [sitk.Euler2DTransform, sitk.Similarity2DTransform, sitk.AffineTransform],
)
def test_register_image_intensities_transform_types(sitk_transform_type):
    # AffineTransform could not be constructed (default transform type)
    source_img, target_img = _images(3, 2)
    transform = _register_image_intensities(
        source_img, target_img, sitk_transform_type=sitk_transform_type
    )
    np.testing.assert_allclose(
        transform(POINTS) - POINTS,
        np.tile(_expected_translation(3, 2), (len(POINTS), 1)),
        atol=0.1,
    )


def test_register_image_intensities_with_initial_transform():
    # too far apart without the initial transform
    source_img, target_img = _images(30, 20)
    expected = _expected_translation(30, 20)
    initial_transform = EuclideanTransform(translation=expected + [1.0, -1.0])
    transform = _register_image_intensities(
        source_img, target_img, initial_transform=initial_transform
    )
    np.testing.assert_allclose(
        transform(POINTS) - POINTS, np.tile(expected, (len(POINTS), 1)), atol=0.1
    )


@pytest.mark.parametrize(
    "initial_transform_type", ["homography", "similarity", "rigid"]
)
@pytest.mark.parametrize(
    "sitk_transform_type",
    [sitk.Euler2DTransform, sitk.Similarity2DTransform, sitk.AffineTransform],
)
def test_register_image_intensities_with_initial_transform_of_other_type(
    initial_transform_type, sitk_transform_type
):
    # initial transforms that are not exactly of the registered type (e.g. nearly
    # rigid homographies from feature-based registration) could not be set
    source_img, target_img = _images(30, 20)
    expected = _expected_translation(30, 20)
    tx, ty = expected + [1.0, -1.0]
    initial_transform = {
        "homography": ProjectiveTransform(
            np.array([[1.0, -1e-7, tx], [1e-7, 1.0 + 2e-7, ty], [1e-7, 0.0, 1.0]])
        ),
        "similarity": SimilarityTransform(scale=1.02, translation=(tx, ty)),
        "rigid": EuclideanTransform(translation=(tx, ty)),
    }[initial_transform_type]
    transform = _register_image_intensities(
        source_img,
        target_img,
        initial_transform=initial_transform,
        sitk_transform_type=sitk_transform_type,
    )
    np.testing.assert_allclose(
        transform(POINTS) - POINTS, np.tile(expected, (len(POINTS), 1)), atol=0.1
    )


def test_register_image_intensities_is_reproducible():
    # random metric sampling with a fixed seed (differences in the order of 1e-14
    # are due to multi-threaded metric evaluation)
    assert MattesMutualInformationSITKMetric().sampling_seed != sitk.sitkWallClock
    source_img, target_img = _images(8, 4)
    transform1 = _register_image_intensities(source_img, target_img)
    transform2 = _register_image_intensities(source_img, target_img)
    np.testing.assert_allclose(transform1.params, transform2.params, atol=1e-9)
    transform3 = _register_image_intensities(source_img, target_img, sampling_seed=1)
    assert not np.allclose(transform1.params, transform3.params, atol=1e-9)


def test_register_image_intensities_3d_is_not_supported():
    img = xr.DataArray(np.zeros((2, 10, 10)), dims=("c", "y", "x"))
    with pytest.raises(NotImplementedError):
        _register_image_intensities(img, img)


# interactive registration: layers in the coordinates of the cell centroids


@pytest.mark.parametrize("scale", [None, SCALE])
def test_layer_translate(scale):
    pytest.importorskip("napari")
    from spellmatch.registration.interactive._interactive import _get_layer_translate

    mask = np.zeros((20, 30), dtype=np.uint16)
    mask[3, 4] = 1
    mask = xr.DataArray(mask, dims=("y", "x"))
    img = xr.DataArray(np.zeros((2, 20, 30)), dims=("c", "y", "x"))
    if scale is not None:
        mask.attrs["scale"] = scale
        img.attrs["scale"] = scale
    layer_scale = np.asarray(scale if scale is not None else (1.0, 1.0))
    # world coordinates (y, x) of pixel (3, 4) = cell centroid (x, y)
    expected = compute_points(mask).to_numpy()[0, ::-1]
    for data in (mask, img):
        translate = _get_layer_translate(data)
        np.testing.assert_allclose(translate + np.array([3, 4]) * layer_scale, expected)
