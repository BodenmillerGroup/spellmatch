from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from skimage.transform import AffineTransform, EuclideanTransform

from spellmatch import io


def _scores(n1: int, n2: int, dtype=np.float32) -> xr.DataArray:
    rng = np.random.default_rng(0)
    return xr.DataArray(
        rng.random((n1, n2)).astype(dtype),
        coords={
            "img.tiff (source)": np.arange(1, n1 + 1),
            "img.tiff (target)": np.arange(1001, 1001 + n2),
        },
    )


# scores


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scores_round_trip(tmp_path: Path, dtype):
    scores = _scores(30, 40, dtype=dtype)
    io.write_scores(tmp_path / "scores.nc", scores)
    with (tmp_path / "scores.nc").open("rb") as f:
        assert f.read(4) == b"\x89HDF"  # NETCDF4 (HDF5)
    read_scores = io.read_scores(tmp_path / "scores.nc")
    xr.testing.assert_identical(read_scores, scores)
    assert read_scores.dtype == dtype


def test_read_scores_are_independent_of_the_file(tmp_path: Path):
    # the file can be overwritten (e.g. when re-running) without changing read scores
    io.write_scores(tmp_path / "scores.nc", _scores(30, 40))
    read_scores = io.read_scores(tmp_path / "scores.nc")
    io.write_scores(tmp_path / "scores.nc", _scores(30, 40) + 1)
    xr.testing.assert_identical(read_scores, _scores(30, 40))


def test_scores_are_compressed(tmp_path: Path):
    # mostly zeros (e.g. with max_spatial_cdist)
    scores = _scores(300, 300) * (np.eye(300, dtype=np.float32))
    io.write_scores(tmp_path / "scores.nc", scores)
    assert (tmp_path / "scores.nc").stat().st_size < scores.nbytes / 10


def test_write_scores_does_not_modify_the_scores(tmp_path: Path):
    scores = _scores(3, 4)
    io.write_scores(tmp_path / "scores.nc", scores)
    assert "compression" not in scores.encoding


def test_read_netcdf3_scores(tmp_path: Path):
    # scores files written by previous versions
    scores = _scores(30, 40, dtype=np.float64)
    scores.to_netcdf(tmp_path / "scores.nc", format="NETCDF3_CLASSIC", engine="scipy")
    xr.testing.assert_identical(io.read_scores(tmp_path / "scores.nc"), scores)


# transforms


@pytest.mark.parametrize(
    "transform",
    [
        EuclideanTransform(rotation=0.3, translation=(5, -2)),
        AffineTransform(scale=(1.1, 0.9), shear=0.1),
        EuclideanTransform(rotation=(0.1, 0.2, 0.3), dimensionality=3),
    ],
    ids=["rigid", "affine", "3d"],
)
def test_transform_round_trip(tmp_path: Path, transform):
    io.write_transform(tmp_path / "transform.npy", transform)
    read_transform = io.read_transform(tmp_path / "transform.npy")
    np.testing.assert_array_equal(read_transform.params, transform.params)


def test_read_transform_with_wrong_shape_raises(tmp_path: Path):
    np.save(tmp_path / "transform.npy", np.eye(2))
    with pytest.raises(io.SpellmatchIOException):
        io.read_transform(tmp_path / "transform.npy")


# assignments


def test_assignment_round_trip(tmp_path: Path):
    assignment = pd.DataFrame(
        {"img.tiff (source)": [1, 2, 3], "img.tiff (target)": [11, 13, 12]}
    )
    io.write_assignment(tmp_path / "assignment.csv", assignment)
    pd.testing.assert_frame_equal(
        io.read_assignment(tmp_path / "assignment.csv"), assignment
    )


def test_read_malformed_assignment_raises(tmp_path: Path):
    pd.DataFrame({"a": [1], "b": [2], "c": [3]}).to_csv(
        tmp_path / "assignment.csv", index=False
    )
    with pytest.raises(io.SpellmatchIOException):
        io.read_assignment(tmp_path / "assignment.csv")
