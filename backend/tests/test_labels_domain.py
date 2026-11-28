"""Pairing-bound arithmetic: exhaustive cross-check and analytic edge cases."""

import itertools

import numpy as np
import pytest

from src.domain.labels import (
    PairingInfeasible,
    assert_feasible_layout,
    candidate_matrix,
    count_matchings,
    merge_layout,
    pairing_bounds,
    validate_layout,
)
from src.domain.records import normalize_rows
from src.domain.fixtures import demo_rows
from src.domain.settings import TARGET


def brute_force(predictions, measured, allowed):
    values = []
    size = len(predictions)
    for perm in itertools.permutations(range(size)):
        if all(allowed[i, perm[i]] for i in range(size)):
            values.append(float(np.sum((np.asarray(predictions) - np.asarray(measured)[list(perm)]) ** 2)))
    return values


@pytest.mark.parametrize("size", range(1, 7))
def test_bounds_match_brute_force_over_random_allowed_matrices(size):
    rng = np.random.default_rng(size)
    for _ in range(40):
        predictions = rng.normal(size=size)
        measured = rng.normal(size=size)
        allowed = rng.random((size, size)) < 0.65
        bounds = pairing_bounds(predictions, measured, allowed)
        values = brute_force(predictions, measured, allowed)
        assert bounds.feasible == bool(values)
        assert bounds.pairings == count_matchings(allowed)
        if values:
            assert bounds.min_sse == pytest.approx(min(values), abs=1e-9)
            assert bounds.max_sse == pytest.approx(max(values), abs=1e-9)


def test_full_relaxation_lower_bound_is_at_most_upper_bound_and_point_permutation_sits_inside():
    predictions = np.array([4.9, 5.1, 3.2, 5.6])
    measured = np.array([5.0, 4.8, 5.5, 3.0])
    allowed = np.ones((4, 4), dtype=bool)
    bounds = pairing_bounds(predictions, measured, allowed)
    assert bounds.pairings == 24
    point = float(np.sum((predictions - measured) ** 2))
    assert bounds.min_sse <= point <= bounds.max_sse


def test_forbidden_diagonal_forces_a_rotation_and_raises_lower_sse():
    predictions = np.array([1.0, 2.0, 3.0])
    measured = np.array([1.0, 2.0, 3.0])
    identity = pairing_bounds(predictions, measured, np.eye(3, dtype=bool))
    assert identity.min_sse == 0.0 and identity.max_sse == 0.0 and identity.pairings == 1
    rotate = np.ones((3, 3), dtype=bool)
    rotate[np.diag_indices(3)] = False
    rotated = pairing_bounds(predictions, measured, rotate)
    assert rotated.feasible and rotated.pairings == 2
    assert rotated.min_sse > 0.0


def test_no_perfect_pairing_reports_infeasible():
    allowed = np.array([[True, True, False], [True, True, False], [False, False, False]])
    bounds = pairing_bounds(np.zeros(3), np.zeros(3), allowed)
    assert not bounds.feasible and bounds.pairings == 0


def test_empty_batch_is_trivially_feasible():
    bounds = pairing_bounds(np.array([]), np.array([]), np.empty((0, 0), dtype=bool))
    assert bounds.feasible and bounds.min_sse == 0.0 and bounds.max_sse == 0.0


def _records():
    return normalize_rows(demo_rows())


def test_layout_rejects_non_holdout_and_cross_batch():
    records = _records()
    with pytest.raises(ValueError):
        validate_layout(records, {"unlabeled": ["GP-C01-01"]})
    with pytest.raises(ValueError):
        validate_layout(records, {"unlabeled": ["GP-H01-01", "GP-H02-01"],
                                  "allowed": [["GP-H01-01", "GP-H02-01"]]})


def test_relaxation_beats_forbidden_even_when_both_declared():
    records = _records()
    layout = validate_layout(records, {
        "unlabeled": ["GP-H01-01", "GP-H01-02"],
        "forbidden": [["GP-H01-01", "GP-H01-02"]],
        "allowed": [["GP-H01-01", "GP-H01-02"]],
    })
    matrix = candidate_matrix(["GP-H01-01", "GP-H01-02"], layout)
    assert matrix[0, 1]


def test_merge_layout_unions_and_deduplicates():
    merged = merge_layout({"unlabeled": ["A"], "allowed": [["A", "B"]]},
                          {"unlabeled": ["A", "C"], "forbidden": [["C", "B"]]})
    assert merged["unlabeled"] == ["A", "C"]
    assert merged["allowed"] == [("A", "B")]
    assert merged["forbidden"] == [("C", "B")]


def test_assert_feasible_layout_flags_unpairable_batch():
    records = _records()
    layout = {
        "unlabeled": ["GP-H01-01", "GP-H01-02", "GP-H01-03"],
        "forbidden": [["GP-H01-01", "GP-H01-03"], ["GP-H01-02", "GP-H01-03"],
                      ["GP-H01-03", "GP-H01-01"], ["GP-H01-03", "GP-H01-02"],
                      ["GP-H01-03", "GP-H01-03"]],
    }
    with pytest.raises(PairingInfeasible):
        assert_feasible_layout(records, layout)
