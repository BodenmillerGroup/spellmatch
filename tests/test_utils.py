import logging

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.ndimage import gaussian_filter, median_filter
from shapely.geometry import box
from skimage.transform import EuclideanTransform

from spellmatch.utils import (
    compute_intensities,
    compute_max2,
    compute_points,
    create_bounding_box,
    filter_outlier_points,
    get_function_by_name,
    make_unique_names,
    preprocess_image,
    restore_outlier_scores,
    transform_bounding_box,
    transform_points,
)


def _mask_2d() -> xr.DataArray:
    mask = np.zeros((20, 30), dtype=np.uint16)
    mask[2:5, 3:6] = 1  # centroid (row 3, col 4)
    mask[10:14, 20:25] = 7  # centroid (row 11.5, col 22)
    return xr.DataArray(mask, dims=("y", "x"))


def _mask_3d() -> xr.DataArray:
    mask = np.zeros((10, 20, 30), dtype=np.uint16)
    mask[1:4, 2:5, 3:6] = 1  # centroid (plane 2, row 3, col 4)
    return xr.DataArray(mask, dims=("z", "y", "x"))


# cell coordinates (centered, physical units)


def test_compute_points():
    points = compute_points(_mask_2d())
    assert list(points.columns) == ["x", "y"]
    assert points.index.name == "cell"
    np.testing.assert_array_equal(points.index, [1, 7])
    # pixel centers relative to the image center
    np.testing.assert_allclose(points.to_numpy(), [[-10.5, -6.5], [7.5, 2.0]])


def test_compute_points_anisotropic():
    # scale in the order of the mask dimensions (y, x)
    mask = _mask_2d()
    mask.attrs["scale"] = (2.0, 0.5)
    points = compute_points(mask)
    np.testing.assert_allclose(points.to_numpy(), [[-5.25, -13.0], [3.75, 4.0]])


def test_compute_points_anisotropic_3d():
    # scale in the order of the mask dimensions (z, y, x)
    mask = _mask_3d()
    mask.attrs["scale"] = (3.0, 2.0, 0.5)
    points = compute_points(mask)
    assert list(points.columns) == ["x", "y", "z"]
    x, y, z = 4 - 15 + 0.5, 3 - 10 + 0.5, 2 - 5 + 0.5
    np.testing.assert_allclose(points.to_numpy(), [[0.5 * x, 2.0 * y, 3.0 * z]])


@pytest.mark.parametrize("scale", [None, (2.0, 0.5)])
def test_create_bounding_box(scale):
    mask = _mask_2d()
    if scale is not None:
        mask.attrs["scale"] = scale
    bbox = create_bounding_box(mask)
    sy, sx = scale if scale is not None else (1.0, 1.0)
    np.testing.assert_allclose(bbox.bounds, (-15 * sx, -10 * sy, 15 * sx, 10 * sy))
    # consistent with the cell coordinates: all pixel centers lie inside
    full_mask = xr.DataArray(np.arange(1, 601).reshape(20, 30), dims=("y", "x"))
    full_mask.attrs.update(mask.attrs)
    points = compute_points(full_mask)
    assert len(filter_outlier_points(points, bbox, 0)) == 600


def test_create_bounding_box_3d_is_not_supported():
    with pytest.raises(NotImplementedError):
        create_bounding_box(_mask_3d())


# intensities


def _img() -> xr.DataArray:
    mask = _mask_2d().to_numpy()
    img = np.stack([mask * 1.0, np.full(mask.shape, 2.0)])
    return xr.DataArray(img, coords={"c": ["a", "b"]}, dims=("c", "y", "x"))


def test_compute_intensities():
    intensities = compute_intensities(_img(), _mask_2d())
    assert list(intensities.columns) == ["a", "b"]
    np.testing.assert_array_equal(intensities.index, [1, 7])
    np.testing.assert_allclose(intensities.to_numpy(), [[1.0, 2.0], [7.0, 2.0]])


def test_compute_intensities_with_transform():
    intensities = compute_intensities(
        _img(), _mask_2d(), intensity_transform=np.arcsinh
    )
    np.testing.assert_allclose(
        intensities.to_numpy(), np.arcsinh([[1.0, 2.0], [7.0, 2.0]])
    )


@pytest.mark.parametrize("shape", [(20, 30), (30, 30)], ids=["non-square", "square"])
def test_compute_intensities_single_channel(shape):
    # single-channel images (without channel dimension) were transposed
    mask = np.zeros(shape, dtype=np.uint16)
    mask[2:5, 10:15] = 1
    mask[12:15, 3:6] = 7
    img = xr.DataArray(mask * 1.0, dims=("y", "x"))
    intensities = compute_intensities(img, xr.DataArray(mask, dims=("y", "x")))
    np.testing.assert_allclose(intensities.to_numpy().ravel(), [1.0, 7.0])


def test_compute_intensities_3d():
    mask = _mask_3d()
    img = np.stack([mask.to_numpy() * 1.0, np.full(mask.shape, 2.0)], axis=1)
    img = xr.DataArray(img, coords={"c": ["a", "b"]}, dims=("z", "c", "y", "x"))
    intensities = compute_intensities(img, mask)
    np.testing.assert_allclose(intensities.to_numpy(), [[1.0, 2.0]])


# image preprocessing (per channel)


def _two_channel_img() -> xr.DataArray:
    rng = np.random.default_rng(0)
    img = np.stack(
        [rng.uniform(0, 1, size=(20, 30)), rng.uniform(100, 1000, size=(20, 30))]
    )
    return xr.DataArray(img, coords={"c": ["a", "b"]}, dims=("c", "y", "x"))


@pytest.mark.parametrize(
    "kwargs, filter_2d",
    [
        (
            {"median_filter_size": 3},
            lambda x: median_filter(x, size=3),
        ),
        (
            {"clipping_quantile": 0.9},
            lambda x: np.clip(x, None, np.quantile(x, 0.9)),
        ),
        (
            {"gaussian_filter_sigma": 1.0},
            lambda x: gaussian_filter(x, 1.0),
        ),
    ],
    ids=["median", "clipping", "gaussian"],
)
def test_preprocess_image_per_channel(kwargs, filter_2d):
    img = _two_channel_img()
    result = preprocess_image(img, **kwargs)
    for c in range(2):
        np.testing.assert_allclose(
            result.to_numpy()[c], filter_2d(img.to_numpy()[c]), rtol=1e-12
        )


def test_preprocess_image_single_channel():
    img = _two_channel_img().isel(c=0, drop=True)
    result = preprocess_image(img, clipping_quantile=0.9, gaussian_filter_sigma=1.0)
    x = img.to_numpy()
    expected = gaussian_filter(np.clip(x, None, np.quantile(x, 0.9)), 1.0)
    np.testing.assert_allclose(result.to_numpy(), expected)


def test_preprocess_image_does_not_modify_the_image():
    img = _two_channel_img()
    original = img.copy()
    preprocess_image(img, clipping_quantile=0.5, gaussian_filter_sigma=1.0)
    xr.testing.assert_identical(img, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32])
def test_preprocess_image_integer(dtype):
    # filters of integer images were truncated to the integer data type
    img = np.zeros((3, 3), dtype=dtype)
    img[1, 1] = 3
    result = preprocess_image(
        xr.DataArray(img, dims=("y", "x")), gaussian_filter_sigma=1.0
    )
    assert result.dtype == np.float32
    np.testing.assert_allclose(
        result.to_numpy(), gaussian_filter(img.astype(np.float32), 1.0), rtol=1e-6
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_preprocess_image_keeps_floating_point_data_type(dtype):
    img = _two_channel_img().astype(dtype)
    assert preprocess_image(img, gaussian_filter_sigma=1.0).dtype == dtype


# transforms and outlier filtering


def test_transform_points():
    points = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 0.0]}, index=[3, 4])
    transform = EuclideanTransform(rotation=np.pi / 2, translation=(1, 2))
    transformed = transform_points(points, transform)
    pd.testing.assert_index_equal(transformed.index, points.index)
    np.testing.assert_allclose(transformed.to_numpy(), [[1.0, 2.0], [1.0, 3.0]])
    np.testing.assert_array_equal(points.to_numpy(), [[0.0, 0.0], [1.0, 0.0]])
    assert transform_points(points, transform, inplace=True) is None
    pd.testing.assert_frame_equal(points, transformed)


def test_transform_bounding_box():
    bbox = box(0, 0, 2, 1)
    transformed = transform_bounding_box(
        bbox, EuclideanTransform(rotation=np.pi / 2, translation=(1, 2))
    )
    np.testing.assert_allclose(transformed.bounds, (0, 2, 1, 4), atol=1e-12)


@pytest.mark.parametrize(
    "outlier_dist, expected", [(0.0, [1]), (2.0, [1, 2]), (10.0, [1, 2, 3])]
)
def test_filter_outlier_points(outlier_dist, expected):
    points = pd.DataFrame(
        {"x": [5.0, 11.5, 18.0], "y": [5.0, 5.0, 5.0]}, index=[1, 2, 3]
    )
    filtered = filter_outlier_points(points, box(0, 0, 10, 10), outlier_dist)
    assert list(filtered.index) == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_restore_outlier_scores(dtype):
    filtered_scores = xr.DataArray(
        np.array([[0.5, 0.25]], dtype=dtype),
        coords={"source": [2], "target": [30, 10]},
    )
    scores = restore_outlier_scores(
        np.array([1, 2, 3]), np.array([10, 20, 30]), filtered_scores
    )
    assert scores.dtype == dtype
    assert scores.dims == ("source", "target")
    np.testing.assert_array_equal(scores.coords["source"], [1, 2, 3])
    np.testing.assert_array_equal(scores.coords["target"], [10, 20, 30])
    np.testing.assert_array_equal(
        scores.to_numpy(), [[0, 0, 0], [0.25, 0, 0.5], [0, 0, 0]]
    )


# helpers


def test_compute_max2():
    data = np.array([[1.0, 3.0, 2.0], [0.0, 0.0, 5.0]])
    np.testing.assert_array_equal(compute_max2(data, axis=1), [[3.0, 2.0], [5.0, 0.0]])
    np.testing.assert_array_equal(
        compute_max2(data, axis=0), [[1.0, 3.0, 5.0], [0.0, 0.0, 2.0]]
    )


def test_compute_max2_with_a_single_element():
    data = np.array([[4.0], [2.0]])
    np.testing.assert_array_equal(compute_max2(data, axis=1), [[4.0, 0.0], [2.0, 0.0]])


def test_make_unique_names(caplog):
    assert make_unique_names("a", "b") == ("a", "b")
    assert not caplog.records
    with caplog.at_level(logging.WARNING):
        assert make_unique_names("a", "a") == ("a (source)", "a (target)")
    assert any("same name" in r.getMessage() for r in caplog.records)


def test_get_function_by_name():
    assert get_function_by_name("numpy.arcsinh") is np.arcsinh
    assert get_function_by_name("abs") is abs
    with pytest.raises(AttributeError):
        get_function_by_name("does_not_exist")
    with pytest.raises(ImportError):
        get_function_by_name("does_not_exist.f")
