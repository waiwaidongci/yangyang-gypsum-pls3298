"""Pairing-bound reports and the per-batch download gate on the demo ledger."""

import numpy as np
import pytest

from src.domain.labels import PairingInfeasible
from src.domain.project import analyze, demo_rows
from src.domain.evaluation import label_bounds
from src.services.execution import claim, execute  # noqa: F401  (import guard)


def _bounds(result):
    return next(table for table in result["tables"] if table["key"] == "label_bounds")


def _batch_rows(result):
    return {row["batch_id"]: row for row in _bounds(result)["rows"] if row["scope"] == "batch"}


def test_no_lost_labels_gives_point_bounds_and_passes():
    result = analyze(demo_rows(), {})
    assert result["label_gate"] == "pass"
    rows = _batch_rows(result)
    for row in rows.values():
        assert row["unlabeled_strips"] == 0
        assert row["pairings"] == 1
        assert row["min_reduction_mpa2"] == row["max_reduction_mpa2"]
        assert row["gate"] == "pass"
    overall = _bounds(result)["rows"][0]
    assert overall["min_reduction_mpa2"] == overall["max_reduction_mpa2"]


def test_batch_with_three_lost_labels_bounds_bracket_point_estimate():
    rows = demo_rows()
    layout = {"unlabeled": ["GP-H01-01", "GP-H01-02", "GP-H01-03"]}
    result = analyze(rows, {}, layout)
    batch = _batch_rows(result)["GP-H01"]
    assert batch["unlabeled_strips"] == 3
    assert batch["pairings"] == 6
    assert batch["min_reduction_mpa2"] <= batch["max_reduction_mpa2"]
    # Other untouched batches stay point-valued.
    assert _batch_rows(result)["GP-H02"]["pairings"] == 1


def test_lost_labels_table_needs_no_measured_values_but_readings_stay_present():
    rows = demo_rows()
    layout = {"unlabeled": ["GP-H01-01", "GP-H01-02"]}
    result = analyze(rows, {}, layout)
    trace = next(table for table in result["tables"] if table["key"] == "holdout_predictions")["rows"]
    lost = {row["id"]: row for row in trace if row["id"] in layout["unlabeled"]}
    assert all(row["actual_mpa"] is None and row["error_mpa"] is None for row in lost.values())
    assert all(row["predicted_mpa"] is not None for row in lost.values())
    assert all(row["label_uncertain"] for row in lost.values())


def test_whole_batch_lost_can_fail_the_gate():
    rows = demo_rows()
    layout = {"unlabeled": [row["id"] for row in rows if row["batch_id"] == "GP-H02"]}
    result = analyze(rows, {}, layout)
    batch = _batch_rows(result)["GP-H02"]
    assert batch["pairings"] == 720
    assert batch["min_reduction_mpa2"] <= 0 < batch["max_reduction_mpa2"]
    assert batch["gate"] == "hold" and result["label_gate"] == "hold"


def test_explicit_point_relation_shrinks_bounds_to_single_pairing():
    rows = demo_rows()
    lost = [row["id"] for row in rows if row["batch_id"] == "GP-H01"]
    layout = {"unlabeled": lost}
    full = _batch_rows(analyze(rows, {}, layout))["GP-H01"]
    assert full["pairings"] > 1
    # Forbid every off-diagonal relation so only the identity pairing remains.
    forbidden = [[a, b] for a in lost for b in lost if a != b]
    pin = _batch_rows(analyze(rows, {}, {"unlabeled": lost, "forbidden": forbidden}))["GP-H01"]
    assert pin["pairings"] == 1
    assert pin["min_reduction_mpa2"] == pin["max_reduction_mpa2"]


def test_unpairable_layout_raises_before_any_result():
    rows = demo_rows()
    layout = {
        "unlabeled": ["GP-H01-01", "GP-H01-02", "GP-H01-03"],
        "forbidden": [["GP-H01-01", "GP-H01-03"], ["GP-H01-02", "GP-H01-03"],
                      ["GP-H01-03", "GP-H01-01"], ["GP-H01-03", "GP-H01-02"],
                      ["GP-H01-03", "GP-H01-03"]],
    }
    with pytest.raises(PairingInfeasible):
        analyze(rows, {}, layout)


def test_gate_tables_are_present_and_typed():
    result = analyze(demo_rows(), {})
    keys = [table["key"] for table in result["tables"]]
    assert {"label_layout", "label_bounds", "label_basis"}.issubset(keys)
    basis = next(table for table in result["tables"] if table["key"] == "label_basis")["rows"][0]
    assert basis["gate"] == "pass" and basis["feasible"] is True
    assert set(result["metrics"]) >= {"标签配对闸门", "总体最小均方误差降幅（MPa²）"}
