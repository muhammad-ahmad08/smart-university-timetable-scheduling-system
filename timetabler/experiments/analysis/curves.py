"""History alignment, convergence aggregation, best-known and Pareto helpers."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from math import nan
from typing import Any

import numpy as np


def align(
    histories: Sequence[Sequence[dict[str, Any]]],
    x_axis: str,
    grid: Sequence[float],
    value: str = "best_cost",
) -> list[list[float]]:
    """Resample every history onto a common grid by carrying values forward.

    Each run is a step function: the value at a grid point is the last recorded
    value at or before it, and before the first row we use the first row's
    value.  Runs with no rows produce ``NaN`` so aggregation can ignore them
    without silently inventing data.
    """

    axis = np.asarray(list(grid), dtype=np.float64)
    aligned: list[list[float]] = []
    for history in histories:
        rows = [row for row in history if x_axis in row and value in row]
        if not rows:
            aligned.append([nan] * len(axis))
            continue
        rows.sort(key=lambda row: float(row[x_axis]))
        xs = [float(row[x_axis]) for row in rows]
        values = [float(row[value]) for row in rows]
        carried: list[float] = []
        for point in axis:
            index = bisect_right(xs, float(point)) - 1
            carried.append(values[index] if index >= 0 else values[0])
        aligned.append(carried)
    return aligned


def aggregate(aligned: Sequence[Sequence[float]]) -> dict[str, list[float]]:
    """Return per-grid median, min and max, ignoring missing histories."""

    if not aligned:
        return {"median": [], "min": [], "max": []}
    matrix = np.asarray(aligned, dtype=np.float64)
    if matrix.size == 0:
        return {"median": [], "min": [], "max": []}
    with np.errstate(all="ignore"):
        return {
            "median": [float(value) for value in np.nanmedian(matrix, axis=0)],
            "min": [float(value) for value in np.nanmin(matrix, axis=0)],
            "max": [float(value) for value in np.nanmax(matrix, axis=0)],
        }


def best_known_soft(
    rows: Iterable[dict[str, Any]],
    group_keys: Sequence[str] = ("dataset_id", "budget_mode"),
) -> dict[tuple[Any, ...], float]:
    """Minimum feasible ``soft_total`` per dataset/budget group."""

    best: dict[tuple[Any, ...], float] = {}
    for row in rows:
        if not bool(row.get("feasible", False)):
            continue
        soft = row.get("soft_total")
        if soft is None:
            continue
        key = tuple(row.get(name) for name in group_keys)
        value = float(soft)
        if key not in best or value < best[key]:
            best[key] = value
    return best


def time_to_5pct(
    history: Sequence[dict[str, Any]],
    best_known: float,
) -> dict[str, float | int | None]:
    """First row within 5% of best known after reaching a feasible solution."""

    threshold = 1.05 * float(best_known)
    for row in history:
        hv = row.get("best_hv")
        soft = row.get("best_soft")
        if hv is None or soft is None:
            continue
        if float(hv) <= 0.0 and float(soft) <= threshold:
            time_value = row.get("elapsed_s")
            evals_value = row.get("evaluations")
            return {
                "time_to_5pct_s": float(time_value) if time_value is not None else None,
                "evals_to_5pct": int(evals_value) if evals_value is not None else None,
            }
    return {"time_to_5pct_s": None, "evals_to_5pct": None}


def pareto_front(points: Sequence[tuple[float, float]], minimize: tuple[bool, bool] = (True, True)) -> list[int]:
    """Return indices of non-dominated points in stable input order.

    A point dominates another when it is no worse on every objective and
    strictly better on at least one.  Duplicate points do not dominate each
    other, so every copy of a non-dominated point is retained.
    """

    def better(left: float, right: float, lower_is_better: bool) -> bool:
        return left < right if lower_is_better else left > right

    def no_worse(left: float, right: float, lower_is_better: bool) -> bool:
        return left <= right if lower_is_better else left >= right

    front: list[int] = []
    for idx, point in enumerate(points):
        dominated = False
        for other_idx, other in enumerate(points):
            if other_idx == idx:
                continue
            no_worse_all = all(
                no_worse(other[axis], point[axis], minimize[axis]) for axis in range(len(point))
            )
            strictly_better = any(
                better(other[axis], point[axis], minimize[axis]) for axis in range(len(point))
            )
            if no_worse_all and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(idx)
    return front


__all__ = ["aggregate", "align", "best_known_soft", "pareto_front", "time_to_5pct"]
