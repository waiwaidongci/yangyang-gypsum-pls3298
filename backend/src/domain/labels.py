"""Resolve dropped holdout labels and bound the error reduction over every allowed pairing.

Some holdout strips lose the link between their near-infrared reading and the
destructive flexural measurement.  The readings and the measured strengths are
both complete; only the one-to-one association inside the production batch is
unknown.  For a batch with ``n`` label-lost strips there are up to ``n!``
allowed pairings.  The frozen model predicts each reading independently, while
the training-mean baseline is unaffected by how the measured values are paired.
So the reduction in mean squared error (baseline minus model) has a well
defined lower and upper bound obtained from two linear assignment problems.

The module is intentionally dependency-light (NumPy + SciPy) so the arithmetic
can be reused by the worker, scripts and tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# Exact pairings are counted by bitmask DP up to this batch size.
COUNT_LIMIT = 16


class LabelLayoutError(ValueError):
    """The declared label layout is inconsistent with the ledger."""


class PairingInfeasible(LabelLayoutError):
    """No complete one-to-one pairing exists for a batch (配不齐)."""


def empty_layout() -> dict:
    return {"unlabeled": [], "allowed": [], "forbidden": []}


def normalize_layout(layout: dict | None) -> dict:
    """Validate and canonicalise a stored label layout."""
    if not layout:
        return empty_layout()
    if not isinstance(layout, dict):
        raise LabelLayoutError("标签布局须为对象。")
    # ``forbid`` is accepted as an input alias for ``forbidden``.
    if "forbid" in layout and "forbidden" not in layout:
        layout = {**layout, "forbidden": layout["forbid"]}
    unknown = set(layout) - {"unlabeled", "allowed", "forbidden"}
    if unknown:
        raise LabelLayoutError("标签布局含未知字段：" + "、".join(sorted(unknown)))

    def ids(value, field_name):
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            raise LabelLayoutError(f"标签布局的 {field_name} 须为数组。")
        result = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise LabelLayoutError(f"标签布局的 {field_name} 须为试条编号。")
            result.append(item.strip())
        return result

    def pairs(value):
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            raise LabelLayoutError("标签布局的候选关系须为二元数组。")
        result = []
        for item in value:
            if (not isinstance(item, (list, tuple)) or len(item) != 2
                    or not all(isinstance(part, str) and part.strip() for part in item)):
                raise LabelLayoutError("每条候选关系须为两个试条编号组成的二元数组。")
            result.append((item[0].strip(), item[1].strip()))
        return result

    return {
        "unlabeled": ids(layout.get("unlabeled"), "unlabeled"),
        "allowed": pairs(layout.get("allowed")),
        "forbidden": pairs(layout.get("forbidden")),
    }


def merge_layout(base: dict | None, *updates: dict) -> dict:
    """Return a copy of ``base`` with mappings merged (unions, no duplicates)."""
    merged = normalize_layout(base)
    for update in updates:
        if not update:
            continue
        other = normalize_layout(update)
        merged["unlabeled"] = list(dict.fromkeys([*merged["unlabeled"], *other["unlabeled"]]))
        merged["allowed"] = list(dict.fromkeys([*merged["allowed"], *other["allowed"]]))
        merged["forbidden"] = list(dict.fromkeys([*merged["forbidden"], *other["forbidden"]]))
    return merged


def validate_layout(records: list[dict], layout: dict) -> dict:
    """Check the layout against normalised records and return it canonicalised.

    Every label-lost strip must be a holdout strip; a candidate relation may
    only connect two label-lost strips of the same production batch.
    """
    layout = normalize_layout(layout)
    by_id = {row["id"]: row for row in records}
    seen = set()
    for strip_id in layout["unlabeled"]:
        row = by_id.get(strip_id)
        if row is None:
            raise LabelLayoutError(f"标签缺失清单中的试条 {strip_id} 不在台账内。")
        if row["split"] != "holdout":
            raise LabelLayoutError(f"只有独立留出试条可以声明标签缺失：{strip_id}。")
        if strip_id in seen:
            raise LabelLayoutError(f"试条 {strip_id} 重复声明标签缺失。")
        seen.add(strip_id)
    for kind in ("allowed", "forbidden"):
        for left, right in layout[kind]:
            if left not in seen or right not in seen:
                raise LabelLayoutError(f"候选关系 {left}→{right} 的试条须都在标签缺失清单内。")
            if by_id[left]["batch_id"] != by_id[right]["batch_id"]:
                raise LabelLayoutError(f"候选关系 {left}→{right} 跨越制板批，请整批配对。")
    return layout


def candidate_matrix(unlabeled_ids: list[str], layout: dict) -> np.ndarray:
    """Boolean matrix of allowed reading→measured pairings for one batch.

    ``unlabeled_ids`` are the label-lost strips of a single batch in a stable
    order.  All pairs are allowed by default, then ``forbidden`` pairs are
    removed and ``allowed`` pairs are added back (a relaxation always wins).
    """
    count = len(unlabeled_ids)
    allowed = np.ones((count, count), dtype=bool)
    position = {strip_id: index for index, strip_id in enumerate(unlabeled_ids)}
    for left, right in layout.get("forbidden", ()):
        if left in position and right in position:
            allowed[position[left], position[right]] = False
    for left, right in layout.get("allowed", ()):
        if left in position and right in position:
            allowed[position[left], position[right]] = True
    return allowed


def _solve(weight: np.ndarray, allowed: np.ndarray) -> tuple[list[tuple[int, int]], float] | None:
    """Minimum-weight perfect matching restricted to ``allowed``.

    Forbidden cells are replaced by a sentinel larger than the sum of any
    ``n`` allowed weights, so a feasible all-allowed matching always beats one
    that touches a forbidden cell. Returns the selected pairs and their summed
    *weight*.
    """
    size = weight.shape[0]
    if not allowed.any(axis=1).all() or not allowed.any(axis=0).all():
        return None
    finite = weight[allowed]
    sentinel = (float(np.abs(finite).max()) + 1.0) * (size + 1) if finite.size else 1.0
    matrix = np.where(allowed, weight, sentinel)
    rows, columns = linear_sum_assignment(matrix)
    if len(rows) != size:
        return None
    pairs = list(zip(rows.tolist(), columns.tolist()))
    if any(not allowed[i, j] for i, j in pairs):
        return None
    return pairs, float(sum(weight[i, j] for i, j in pairs))


def count_matchings(allowed: np.ndarray) -> int | None:
    """Exact number of allowed perfect pairings (``None`` when too large to count)."""
    allowed = np.asarray(allowed, dtype=bool)
    size = len(allowed)
    if size == 0:
        return 1
    if size > COUNT_LIMIT:
        return None
    total = 1 << size
    ways = [0] * total
    ways[0] = 1
    for mask in range(total):
        count = ways[mask]
        if not count:
            continue
        row = mask.bit_count()
        if row >= size:
            continue
        row_allowed = allowed[row]
        for column in range(size):
            if not (mask >> column) & 1 and row_allowed[column]:
                ways[mask | (1 << column)] += count
    return ways[total - 1]


@dataclass(frozen=True)
class MatchBounds:
    feasible: bool
    min_sse: float | None = None
    max_sse: float | None = None
    min_pairs: list[tuple[int, int]] = field(default_factory=list)
    max_pairs: list[tuple[int, int]] = field(default_factory=list)
    pairings: int | None = None

    @property
    def multiple(self) -> bool:
        return self.pairings is None or self.pairings > 1


def pairing_bounds(predictions, measured, allowed) -> MatchBounds:
    """Min/max summed squared error over every allowed perfect pairing.

    ``predictions[i]`` belongs to reading ``i``; ``measured[j]`` is the value
    carried by label-lost strip ``j``.  Both arrays share the batch and the
    matrix is square.  ``feasible=False`` signals 配不齐.
    """
    predictions = np.asarray(predictions, dtype=float)
    measured = np.asarray(measured, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    size = len(predictions)
    if predictions.shape != measured.shape or allowed.shape != (size, size):
        raise LabelLayoutError("配对矩阵与试条数量不一致。")
    pairings = count_matchings(allowed)
    if pairings == 0:
        return MatchBounds(False, pairings=0)
    if size == 0:
        return MatchBounds(True, 0.0, 0.0, [], [], 1)
    cost = (predictions[:, None] - measured[None, :]) ** 2
    lowest = _solve(cost, allowed)
    if lowest is None:
        return MatchBounds(False, pairings=pairings)
    # Maximise squared error by minimising its negation; weights may be
    # negative, so the sentinel must exceed the whole negative range too.
    highest = _solve(-cost, allowed)
    if highest is None:
        return MatchBounds(False, pairings=pairings)
    return MatchBounds(True, lowest[1], -highest[1], lowest[0], highest[0], pairings)


def assert_feasible_layout(records: list[dict], layout: dict) -> dict:
    """Validate a layout and reject it early when any batch cannot be paired."""
    layout = validate_layout(records, layout)
    by_id = {row["id"]: row for row in records}
    batches: dict[str, list[str]] = {}
    for strip_id in layout["unlabeled"]:
        batches.setdefault(by_id[strip_id]["batch_id"], []).append(strip_id)
    for batch, ids in batches.items():
        ids.sort()
        allowed = candidate_matrix(ids, layout)
        if count_matchings(allowed) == 0:
            raise PairingInfeasible(
                f"制板批 {batch} 的标签候选关系无法配成完整的一对一，请补充候选关系后重试。")
    return layout


def enumerate_pairings(count: int):
    """Yield every permutation of ``range(count)`` (tests / small batches)."""
    from itertools import permutations
    return permutations(range(count))
