import numpy as np
import pandas as pd
import pytest
import xarray as xr

from spellmatch.assignment import (
    SpellmatchAssignmentException,
    assign,
    validate_assignment,
)

SCORES = xr.DataArray(
    data=np.array(
        [
            [0.9, 0.1, 0.0, 0.0],
            [0.2, 0.0, 0.7, 0.1],
            [0.0, 0.0, 0.8, 0.3],
        ]
    ),
    coords={"source.tiff": [1, 2, 3], "target.tiff": [11, 12, 13, 14]},
)


def _pairs(assignment: pd.DataFrame) -> set[tuple[int, int]]:
    return set(map(tuple, assignment.to_numpy().tolist()))


def test_assignment_columns():
    assignment = assign(SCORES)
    assert list(assignment.columns) == ["source.tiff", "target.tiff"]
    assert _pairs(assignment) == {
        (1, 11), (1, 12), (2, 11), (2, 13), (2, 14), (3, 13), (3, 14)
    }  # fmt: skip


def test_assignment_as_matrix():
    assignment = assign(SCORES, max_assignment=True, as_matrix=True)
    assert assignment.dims == SCORES.dims
    np.testing.assert_array_equal(
        assignment.to_numpy(),
        [[True, False, False, False], [False, False, True, False],
         [False, False, True, False]],
    )  # fmt: skip


def test_scores_are_not_modified():
    scores = SCORES.copy()
    assign(
        scores,
        normalize=True,
        min_score=0.2,
        max_assignment=True,
        assignment_direction="intersect",
    )
    xr.testing.assert_equal(scores, SCORES)


# maximum assignment (reverse: no crash, column-wise maximum)


def test_max_assignment_forward():
    assignment = assign(SCORES, max_assignment=True, assignment_direction="forward")
    # row-wise maximum: one target per source cell
    assert _pairs(assignment) == {(1, 11), (2, 13), (3, 13)}


def test_max_assignment_reverse():
    assignment = assign(SCORES, max_assignment=True, assignment_direction="reverse")
    # column-wise maximum: one source per target cell
    assert _pairs(assignment) == {(1, 11), (1, 12), (3, 13), (3, 14)}


def test_max_assignment_intersect():
    assignment = assign(SCORES, max_assignment=True, assignment_direction="intersect")
    assert _pairs(assignment) == {(1, 11), (3, 13)}


def test_max_assignment_union():
    assignment = assign(SCORES, max_assignment=True, assignment_direction="union")
    assert _pairs(assignment) == {(1, 11), (1, 12), (2, 13), (3, 13), (3, 14)}


def test_reverse_scores():
    reverse_scores = SCORES.copy(data=SCORES.to_numpy()[::-1, :])
    assignment = assign(
        SCORES,
        reverse_scores=reverse_scores,
        max_assignment=True,
        assignment_direction="reverse",
    )
    # column-wise maximum of the reverse scores
    assert _pairs(assignment) == {(3, 11), (3, 12), (1, 13), (1, 14)}


def test_reverse_scores_with_different_shape_raise():
    with pytest.raises(SpellmatchAssignmentException):
        assign(SCORES, reverse_scores=SCORES[:, :2], assignment_direction="reverse")


def test_linear_sum_assignment():
    # one-to-one with the maximum total score (0.9 + 0.7 + 0.3; next best: 1.8)
    assignment = assign(SCORES, linear_sum_assignment=True)
    assert _pairs(assignment) == {(1, 11), (2, 13), (3, 14)}


# score thresholds


def test_normalize_forward():
    # row sums 1.0, 1.0, 1.1: 0.2 / 1.0 < 0.3 and 0.3 / 1.1 < 0.3
    assignment = assign(SCORES, normalize=True, min_score=0.3)
    assert _pairs(assignment) == {(1, 11), (2, 13), (3, 13)}


def test_normalize_reverse():
    # column sums 1.1, 0.1, 1.5, 0.4: 0.2 / 1.1 < 0.3 and 0.1 / 0.4 < 0.3
    assignment = assign(
        SCORES, normalize=True, min_score=0.3, assignment_direction="reverse"
    )
    assert _pairs(assignment) == {(1, 11), (1, 12), (2, 13), (3, 13), (3, 14)}


def test_min_score():
    assignment = assign(SCORES, min_score=0.3)
    assert _pairs(assignment) == {(1, 11), (2, 13), (3, 13), (3, 14)}


def test_min_score_quantile():
    # row maxima 0.9, 0.7, 0.8: the median excludes source cell 2
    assignment = assign(SCORES, min_score_quantile=0.5, max_assignment=True)
    assert _pairs(assignment) == {(1, 11), (3, 13)}


def test_margin_thres():
    # row margins 0.8, 0.5, 0.5
    assignment = assign(SCORES, margin_thres=0.6, max_assignment=True)
    assert _pairs(assignment) == {(1, 11)}


def test_margin_thres_reverse():
    # column margins 0.7, 0.1, 0.1, 0.2 (column maxima 0.9, 0.1, 0.8, 0.3)
    assignment = assign(
        SCORES, margin_thres=0.5, max_assignment=True, assignment_direction="reverse"
    )
    assert _pairs(assignment) == {(1, 11)}


def test_margin_equal_to_thres_is_excluded():
    scores = xr.DataArray(
        np.array([[0.75, 0.25], [1.0, 0.0]]),
        coords={"source": [1, 2], "target": [11, 12]},
    )
    assignment = assign(scores, margin_thres=0.5, max_assignment=True)
    assert _pairs(assignment) == {(2, 11)}


def test_margin_thres_quantile():
    assignment = assign(SCORES, margin_thres_quantile=0.5, max_assignment=True)
    assert _pairs(assignment) == {(1, 11)}


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_margin_with_a_single_source_or_target_cell(direction):
    scores = SCORES[:, :1] if direction == "forward" else SCORES[:1, :]
    assignment = assign(scores, margin_thres=0.5, assignment_direction=direction)
    assert _pairs(assignment) == {(1, 11)}


def test_min_post_assignment_score():
    assignment = assign(SCORES, max_assignment=True, min_post_assignment_score=0.75)
    assert _pairs(assignment) == {(1, 11), (3, 13)}


def test_min_post_assignment_score_quantile():
    # assigned scores 0.9, 0.7, 0.8: the median excludes 0.7
    assignment = assign(
        SCORES, max_assignment=True, min_post_assignment_score_quantile=0.5
    )
    assert _pairs(assignment) == {(1, 11), (3, 13)}


@pytest.mark.parametrize("direction", ["forward", "reverse", "intersect"])
def test_min_post_assignment_score_quantile_without_scores(direction):
    # previously, the quantile of an empty array raised an IndexError
    assignment = assign(
        SCORES,
        min_score=1000,
        min_post_assignment_score_quantile=0.5,
        assignment_direction=direction,
    )
    assert len(assignment) == 0


# validation


def test_validate_assignment():
    assignment = pd.DataFrame({"source.tiff": [1, 2, 3], "target.tiff": [11, 12, 13]})
    validation_assignment = assignment.iloc[[0, 2]]
    assert validate_assignment(assignment, validation_assignment) == 1


def test_validate_assignment_matches_columns_by_position():
    assignment = pd.DataFrame({"source.tiff": [1, 2, 3], "target.tiff": [11, 12, 13]})
    validation_assignment = pd.DataFrame({"Source": [1, 2, 3], "Target": [11, 12, 99]})
    assert validate_assignment(assignment, validation_assignment) == pytest.approx(
        2 / 3
    )
    # previously, a single shared column name was used for merging (100% recovered)
    validation_assignment = pd.DataFrame(
        {"source.tiff": [1, 2, 3], "other.tiff": [91, 92, 93]}
    )
    assert validate_assignment(assignment, validation_assignment) == 0
