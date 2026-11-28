"""Summarize untouched holdout batches and rank pending destructive checks."""

from collections import defaultdict

import numpy as np

from .labels import candidate_matrix, pairing_bounds
from .pls import PLSPath
from .records import predictors
from .settings import FEATURES, TARGET

# A batch clears the download gate only when its worst-case reduction is above
# zero; the tolerance only absorbs binary floating-point noise at exactly zero.
GATE_TOLERANCE = 1e-12


def trace_prediction(records: list[dict], path: PLSPath, count: int,
                     unlabeled: frozenset[str] = frozenset()) -> list[dict]:
    x = predictors(records)
    predictions = path.predict(x, count)
    scores = path.scores(x, count)
    outside = (x < path.low) | (x > path.high)
    result = []
    for record, estimate, latent, flags in zip(records, predictions, scores, outside):
        result.append({
            "id": record["id"], "batch_id": record["batch_id"],
            "predicted_mpa": float(estimate),
            "outside_features": ",".join(field for field, flag in zip(FEATURES, flags) if flag),
            "label_uncertain": record["id"] in unlabeled,
            **{f"score_{number}": round(float(score), 8) for number, score in enumerate(latent, 1)},
        })
    return result


def holdout_diagnostics(records: list[dict], path: PLSPath, count: int,
                        unlabeled: frozenset[str] = frozenset()) -> tuple[list[dict], list[dict]]:
    trace = trace_prediction(records, path, count, unlabeled)
    groups = defaultdict(list)
    for index, (row, record) in enumerate(zip(trace, records)):
        if record["id"] in unlabeled:
            # The measured value exists but its reading association is unknown;
            # the per-batch pairing table covers these strips instead.
            row.update(actual_mpa=None, error_mpa=None)
        else:
            actual = record[TARGET]
            row.update(actual_mpa=actual, error_mpa=row["predicted_mpa"] - actual)
        groups[row["batch_id"]].append(index)
    target_mean = path.target_mean
    results = []
    for scope, batch, index in [
        ("overall", "", list(range(len(trace)))),
        *(("batch", batch, selected) for batch, selected in sorted(groups.items())),
    ]:
        fixed = [i for i in index if trace[i]["actual_mpa"] is not None]
        errors = np.array([trace[i]["error_mpa"] for i in fixed], dtype=float)
        actual = np.array([trace[i]["actual_mpa"] for i in fixed], dtype=float)
        baseline = target_mean - actual
        results.append({
            "scope": scope, "batch_id": batch, "strips": len(index),
            "unlabeled_strips": len(index) - len(fixed),
            "rmse_mpa": round(float(np.sqrt(np.mean(errors ** 2))), 8) if fixed else None,
            "mae_mpa": round(float(np.mean(np.abs(errors))), 8) if fixed else None,
            "bias_mpa": round(float(np.mean(errors)), 8) if fixed else None,
            "baseline_rmse_mpa": round(float(np.sqrt(np.mean(baseline ** 2))), 8) if fixed else None,
            "outside_strips": sum(bool(trace[i]["outside_features"]) for i in index),
        })
    return results, trace


def _rounded(value):
    return round(float(value), 8) if value is not None else None


def _bound_row(scope, batch, strips, unlabeled, pairings, baseline, min_mse, max_mse,
               min_reduction, max_reduction, feasible, gate) -> dict:
    return {
        "scope": scope, "batch_id": batch, "strips": strips, "unlabeled_strips": unlabeled,
        "pairings": pairings,
        "baseline_mse_mpa2": _rounded(baseline),
        "min_mse_mpa2": _rounded(min_mse), "max_mse_mpa2": _rounded(max_mse),
        "min_reduction_mpa2": _rounded(min_reduction), "max_reduction_mpa2": _rounded(max_reduction),
        "feasible": feasible, "gate": gate,
    }


def _passes(reduction: float | None, feasible: bool) -> bool:
    return bool(feasible and reduction is not None and reduction > GATE_TOLERANCE)


def label_bounds(records: list[dict], path: PLSPath, count: int,
                 layout: dict) -> tuple[list[dict], dict]:
    """Per-batch reduction in mean squared error over every allowed pairing.

    ``records`` are the holdout strips.  ``layout['unlabeled']`` lists strips
    whose reading↔measurement association was lost.  For each production batch
    the reduction (training-mean baseline MSE minus model MSE) is bounded by
    solving the cheapest and costliest allowed perfect matching of the lost
    labels.  A batch without lost labels has a single fixed reduction.
    """
    unlabeled = set(layout.get("unlabeled", ()))
    if not records:
        row = _bound_row("overall", "", 0, 0, None, None, None, None, None, None, True, "hold")
        return [row], {"gate": "hold", "feasible": True, "min_reduction_mpa2": None,
                       "max_reduction_mpa2": None, "batch_count": 0, "unlabeled_strips": 0,
                       "batches": []}
    x = predictors(records)
    predictions = path.predict(x, count)
    target_mean = path.target_mean
    by_batch = defaultdict(list)
    for index, record in enumerate(records):
        by_batch[record["batch_id"]].append(index)

    rows = []
    total_strips = total_baseline = total_min = total_max = 0.0
    total_unlabeled = 0
    all_feasible = True
    for batch in sorted(by_batch):
        index = by_batch[batch]
        fixed = [i for i in index if records[i]["id"] not in unlabeled]
        lost = sorted(records[i]["id"] for i in index if records[i]["id"] in unlabeled)
        actual = np.array([records[i][TARGET] for i in index], dtype=float)
        baseline_sse = float(np.sum((target_mean - actual) ** 2))
        fixed_sse = float(sum((predictions[i] - records[i][TARGET]) ** 2 for i in fixed))
        if lost:
            position = {records[i]["id"]: i for i in index}
            read_predictions = np.array([predictions[position[strip]] for strip in lost], dtype=float)
            measured = np.array([records[position[strip]][TARGET] for strip in lost], dtype=float)
            bounds = pairing_bounds(read_predictions, measured, candidate_matrix(lost, layout))
            feasible = bounds.feasible
            pairings = bounds.pairings
            min_sse = fixed_sse + bounds.min_sse if feasible else None
            max_sse = fixed_sse + bounds.max_sse if feasible else None
        else:
            feasible, pairings = True, 1
            min_sse = max_sse = fixed_sse
        strips = len(index)
        baseline_mse = baseline_sse / strips
        if feasible:
            min_mse = min_sse / strips
            max_mse = max_sse / strips
            min_reduction = baseline_mse - max_mse
            max_reduction = baseline_mse - min_mse
            gate = "pass" if _passes(min_reduction, True) else "hold"
        else:
            min_mse = max_mse = min_reduction = max_reduction = None
            gate = "hold"
        rows.append(_bound_row("batch", batch, strips, len(lost), pairings, baseline_mse,
                               min_mse, max_mse, min_reduction, max_reduction, feasible, gate))
        total_strips += strips
        total_unlabeled += len(lost)
        all_feasible = all_feasible and feasible
        if feasible:
            total_baseline += baseline_sse
            total_min += min_sse
            total_max += max_sse

    batch_pass = all(row["gate"] == "pass" for row in rows)
    if all_feasible and total_strips:
        baseline_mse = total_baseline / total_strips
        min_reduction = baseline_mse - total_max / total_strips
        max_reduction = baseline_mse - total_min / total_strips
        overall = _bound_row("overall", "", int(total_strips), total_unlabeled, None,
                             baseline_mse, total_min / total_strips, total_max / total_strips,
                             min_reduction, max_reduction, True, "pass" if batch_pass else "hold")
    else:
        overall = _bound_row("overall", "", int(total_strips), total_unlabeled, None,
                             None, None, None, None, None, all_feasible, "hold")
    rows.insert(0, overall)
    basis = {
        "gate": overall["gate"],
        "feasible": all_feasible,
        "min_reduction_mpa2": overall["min_reduction_mpa2"],
        "max_reduction_mpa2": overall["max_reduction_mpa2"],
        "batch_count": len(by_batch),
        "unlabeled_strips": total_unlabeled,
        "batches": [{key: row[key] for key in
                     ("batch_id", "strips", "unlabeled_strips", "pairings", "feasible",
                      "min_reduction_mpa2", "max_reduction_mpa2", "gate")} for row in rows[1:]],
    }
    return rows, basis


def pending_queue(trace: list[dict], threshold: float) -> tuple[list[dict], int]:
    for row in trace:
        if row["outside_features"]:
            row.update(action="核对读数并优先实测", priority=1)
        elif row["predicted_mpa"] < threshold:
            row.update(action="低于筛查线，优先实测", priority=2)
        else:
            row.update(action="按班次常规实测", priority=3)
    trace.sort(key=lambda row: (row["priority"], row["predicted_mpa"], row["id"]))
    for index, row in enumerate(trace, 1):
        row["position"] = index
    return trace, sum(row["priority"] < 3 for row in trace)
