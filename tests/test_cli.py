"""Regression tests for the command-line interface."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from click.testing import CliRunner
from scipy.ndimage import gaussian_filter
from skimage.transform import EuclideanTransform

from spellmatch import io
from spellmatch.__main__ import KeywordArgumentsParamType, cli


def _invoke(*args) -> "click.testing.Result":  # noqa: F821
    return CliRunner().invoke(cli, [str(arg) for arg in args])


def _mask(shift: int = 0, n_rows: int = 4) -> np.ndarray:
    # 4 x 4 square cells, labeled 1..16 in the same order in all masks
    mask = np.zeros((120, 200), dtype=np.uint16)
    label = 1
    for y in range(20, 20 + 25 * n_rows, 25):
        for x in range(60, 160, 25):
            mask[y : y + 5, x + shift : x + shift + 5] = label
            label += 1
    return mask


def _texture(dx: int = 0, dy: int = 0, sigma: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    texture = gaussian_filter(rng.normal(size=(200, 260)), sigma)
    return texture[50 - dy : 150 - dy, 50 - dx : 210 - dx].astype(np.float32)


def _assignment_is_correct(assignment_file: Path) -> bool:
    assignment = pd.read_csv(assignment_file)
    return len(assignment) == 16 and bool(
        (assignment.iloc[:, 0] == assignment.iloc[:, 1]).all()
    )


# match and assign


def test_match_and_assign(tmp_path: Path):
    tifffile.imwrite(tmp_path / "source.tiff", _mask())
    tifffile.imwrite(tmp_path / "target.tiff", _mask(shift=3))
    result = _invoke(
        "match",
        tmp_path / "source.tiff",
        tmp_path / "target.tiff",
        "--algorithm",
        "icp",
        tmp_path / "scores.nc",
    )
    assert result.exit_code == 0, result.output
    result = _invoke(
        "assign",
        tmp_path / "scores.nc",
        "--max",
        "--direction",
        "forward",
        tmp_path / "assignment.csv",
    )
    assert result.exit_code == 0, result.output
    assert _assignment_is_correct(tmp_path / "assignment.csv")


def _prefix_named_directories(tmp_path: Path) -> None:
    # img_1 sorts before img_10, but transform_img_10_... before transform_img_1_...
    for directory in ("source", "target", "prior"):
        (tmp_path / directory).mkdir()
    for name, shift in (("img_1", 30), ("img_10", -30)):
        tifffile.imwrite(tmp_path / "source" / f"{name}.tiff", _mask())
        tifffile.imwrite(tmp_path / "target" / f"{name}.tiff", _mask(shift=shift))
        np.save(
            tmp_path / "prior" / f"transform_{name}_to_{name}.npy",
            EuclideanTransform(translation=(shift, 0)).params,
        )


def test_match_and_assign_directories_with_prefix_names(tmp_path: Path):
    # transforms, scores and assignments are matched by name, not alphabetically
    _prefix_named_directories(tmp_path)
    result = _invoke(
        "match",
        tmp_path / "source",
        tmp_path / "target",
        "--algorithm",
        "icp",
        "--prior-transforms",
        tmp_path / "prior",
        tmp_path / "scores",
    )
    assert result.exit_code == 0, result.output
    result = _invoke(
        "assign",
        tmp_path / "scores",
        "--max",
        "--direction",
        "forward",
        tmp_path / "assignments",
    )
    assert result.exit_code == 0, result.output
    for name in ("img_1", "img_10"):
        assert _assignment_is_correct(
            tmp_path / "assignments" / f"assignment_{name}_to_{name}.csv"
        )
    # validation assignments, reverse scores and masks
    result = _invoke(
        "assign",
        tmp_path / "scores",
        "--reverse-scores",
        tmp_path / "scores",
        "--source-masks",
        tmp_path / "source",
        "--target-masks",
        tmp_path / "target",
        "--max",
        "--direction",
        "intersect",
        "--validate",
        tmp_path / "assignments",
        tmp_path / "validated",
    )
    assert result.exit_code == 0, result.output
    # files logged for each scores file
    logged_files = {}
    for line in result.output.splitlines():
        label, _, file_name = line.split(" - ", maxsplit=1)[-1].partition(": ")
        if label == "Scores":
            scores_name = file_name.split(" (")[0]
            logged_files[scores_name] = []
        elif label in ("Reverse scores", "Source mask", "Target mask", "Validation"):
            logged_files[scores_name].append(file_name.split(" (")[0])
    assert logged_files == {
        f"scores_{name}_to_{name}.nc": [
            f"scores_{name}_to_{name}.nc",
            f"{name}.tiff",
            f"{name}.tiff",
            f"assignment_{name}_to_{name}.csv",
        ]
        for name in ("img_1", "img_10")
    }
    assert "recovered 100%" in result.output


def test_match_with_arbitrarily_named_prior_transforms(tmp_path: Path):
    # other file names are matched in alphabetical order
    _prefix_named_directories(tmp_path)
    for name, prior_name in (("img_1", "a"), ("img_10", "b")):
        (tmp_path / "prior" / f"transform_{name}_to_{name}.npy").rename(
            tmp_path / "prior" / f"{prior_name}.npy"
        )
    result = _invoke(
        "match",
        tmp_path / "source",
        tmp_path / "target",
        "--algorithm",
        "icp",
        "--prior-transforms",
        tmp_path / "prior",
        tmp_path / "scores",
    )
    assert result.exit_code == 0, result.output
    assert "Prior transform: a.npy" in result.output


def test_match_reverse_with_identical_names(tmp_path: Path):
    (tmp_path / "source").mkdir()
    (tmp_path / "target").mkdir()
    tifffile.imwrite(tmp_path / "source" / "img.tiff", _mask())
    tifffile.imwrite(tmp_path / "target" / "img.tiff", _mask(shift=3, n_rows=3))
    for reverse in ([], ["--reverse"]):
        result = _invoke(
            "match",
            tmp_path / "source" / "img.tiff",
            tmp_path / "target" / "img.tiff",
            "--algorithm",
            "icp",
            *reverse,
            tmp_path / "scores.nc",
        )
        assert result.exit_code == 0, result.output
        scores = io.read_scores(tmp_path / "scores.nc")
        assert scores.dims == ("img.tiff (source)", "img.tiff (target)")
        assert scores.shape == (16, 12)


def test_directories_without_matching_files(tmp_path: Path):
    (tmp_path / "source").mkdir()
    (tmp_path / "target").mkdir()
    tifffile.imwrite(tmp_path / "source" / "img.tif", _mask())
    tifffile.imwrite(tmp_path / "target" / "img.tif", _mask())
    result = _invoke(
        "match",
        tmp_path / "source",
        tmp_path / "target",
        "--algorithm",
        "icp",
        tmp_path / "scores",
    )
    assert result.exit_code == 2
    assert "No *.tiff files found" in result.output


# keyword arguments


def test_keyword_arguments():
    kwargs = KeywordArgumentsParamType().convert(
        "a=1e-6, b=1.0e-6, c=10, d=None, e=False, f=rigid, g=null", None, None
    )
    assert kwargs == {
        "a": 1e-6,
        "b": 1e-6,
        "c": 10,
        "d": None,
        "e": False,
        "f": "rigid",
        "g": None,
    }
    assert isinstance(kwargs["c"], int)
    assert KeywordArgumentsParamType().convert("", None, None) == {}


def test_algorithm_args_in_scientific_notation(tmp_path: Path):
    # 1e-6 was passed as a string
    tifffile.imwrite(tmp_path / "source.tiff", _mask())
    tifffile.imwrite(tmp_path / "target.tiff", _mask(shift=3))
    result = _invoke(
        "match",
        tmp_path / "source.tiff",
        tmp_path / "target.tiff",
        "--algorithm",
        "icp",
        "--algorithm-args",
        "scores_tol=1e-6,transform_tol=None",
        tmp_path / "scores.nc",
    )
    assert result.exit_code == 0, result.output


# registration

FEATURE_ARGS = ("--feature", "SIFT", "--keep", "1.0")


def _write_multichannel_image(path: Path, img: np.ndarray, z: int | None = None):
    rng = np.random.default_rng(1)
    data = np.stack([rng.random(img.shape, dtype=np.float32) for _ in range(2)] + [img])
    if z is not None:
        data = np.stack([data] * z)
    tifffile.imwrite(path, data, photometric="minisblack")


def test_register_features_with_numeric_channel_names(tmp_path: Path):
    # the channel named "1" (index 2) was selected by index
    _write_multichannel_image(tmp_path / "source.tiff", _texture(sigma=3))
    _write_multichannel_image(tmp_path / "target.tiff", _texture(dx=10, sigma=3))
    pd.DataFrame({"name": [2, 0, 1]}).to_csv(tmp_path / "panel.csv", index=False)
    result = _invoke(
        "register",
        "features",
        tmp_path / "source.tiff",
        tmp_path / "target.tiff",
        "--source-panel",
        tmp_path / "panel.csv",
        "--target-panel",
        tmp_path / "panel.csv",
        "--source-channel",
        "1",
        "--target-channel",
        "1",
        *FEATURE_ARGS,
        tmp_path / "transform",
    )
    assert result.exit_code == 0, result.output
    # written to the given file name (without .npy suffix)
    transform = io.read_transform(tmp_path / "transform")
    np.testing.assert_allclose(transform.params[:2, 2], [10, 0], atol=0.5)


@pytest.mark.parametrize("channel", ["c", "2"])
def test_register_channel_selection_for_3d_images(tmp_path: Path, channel):
    # the channel was selected along the z axis
    _write_multichannel_image(tmp_path / "img.tiff", _texture(), z=3)
    pd.DataFrame({"name": ["a", "b", "c"]}).to_csv(tmp_path / "panel.csv", index=False)
    result = _invoke(
        "register",
        "features",
        tmp_path / "img.tiff",
        tmp_path / "img.tiff",
        "--source-panel",
        tmp_path / "panel.csv",
        "--target-panel",
        tmp_path / "panel.csv",
        "--source-channel",
        channel,
        "--target-channel",
        channel,
        tmp_path / "transform.npy",
    )
    assert isinstance(result.exception, NotImplementedError)
    assert "registration is not supported" in str(result.exception)


def test_register_features_failure_exits_with_error(tmp_path: Path):
    img = np.zeros((100, 160), dtype=np.float32)
    img[0, 0] = 1  # no features
    (tmp_path / "source").mkdir()
    (tmp_path / "target").mkdir()
    for name, data in (("a", _texture(sigma=3)), ("b", img)):
        tifffile.imwrite(tmp_path / "source" / f"{name}.tiff", data)
        tifffile.imwrite(tmp_path / "target" / f"{name}.tiff", data)
    result = _invoke(
        "register",
        "features",
        tmp_path / "source",
        tmp_path / "target",
        *FEATURE_ARGS,
        tmp_path / "transforms",
    )
    assert result.exit_code == 1
    assert "Failed to register 1 of 2 image pairs" in result.output
    assert (tmp_path / "transforms" / "transform_a_to_a.npy").exists()


def test_register_intensities_with_initial_transforms_with_prefix_names(
    tmp_path: Path,
):
    # img sorts before img_2, but transform_img_2_... before transform_img_to_...
    for directory in ("source", "target", "initial"):
        (tmp_path / directory).mkdir()
    for name, dx in (("img", 10), ("img_2", -10)):
        tifffile.imwrite(tmp_path / "source" / f"{name}.tiff", _texture())
        tifffile.imwrite(tmp_path / "target" / f"{name}.tiff", _texture(dx=dx))
        np.save(
            tmp_path / "initial" / f"transform_{name}_to_{name}.npy",
            EuclideanTransform(translation=(dx, 0)).params,
        )
    result = _invoke(
        "register",
        "intensities",
        tmp_path / "source",
        tmp_path / "target",
        "--initial-transforms",
        tmp_path / "initial",
        tmp_path / "transforms",
    )
    assert result.exit_code == 0, result.output
    for name, dx in (("img", 10), ("img_2", -10)):
        transform = io.read_transform(
            tmp_path / "transforms" / f"transform_{name}_to_{name}.npy"
        )
        np.testing.assert_allclose(transform.params[:2, 2], [dx, 0], atol=0.5)


def test_register_features_then_intensities(tmp_path: Path):
    # homographies from feature-based registration as initial transforms
    tifffile.imwrite(tmp_path / "source.tiff", _texture(sigma=3))
    tifffile.imwrite(tmp_path / "target.tiff", _texture(dx=10, sigma=3))
    result = _invoke(
        "register",
        "features",
        tmp_path / "source.tiff",
        tmp_path / "target.tiff",
        *FEATURE_ARGS,
        tmp_path / "features.npy",
    )
    assert result.exit_code == 0, result.output
    result = _invoke(
        "register",
        "intensities",
        tmp_path / "source.tiff",
        tmp_path / "target.tiff",
        "--initial-transform",
        tmp_path / "features.npy",
        tmp_path / "intensities.npy",
    )
    assert result.exit_code == 0, result.output
    transform = io.read_transform(tmp_path / "intensities.npy")
    np.testing.assert_allclose(transform.params[:2, 2], [10, 0], atol=0.5)
