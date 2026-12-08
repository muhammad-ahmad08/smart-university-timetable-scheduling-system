"""Teacher fairness metrics shared by the GUI and Spec 7 reports.

Only S2 (teacher runs), S3 (preferences) and S6 (daily balance) can be
attributed to a teacher without inventing numbers; hard teacher clashes are
attributed at the hard weight.  The GUI labels the result exactly that way.
"""

from __future__ import annotations

from statistics import mean, median
from typing import Sequence

import pandas as pd

from timetabler.constraints import CostBreakdown, evaluate
from timetabler.model import Problem, Solution


def gini(values: Sequence[float]) -> float:
    """Return the Gini coefficient; 0 means equal, ``(n-1)/n`` means one holds all."""

    data = [max(0.0, float(value)) for value in values]
    if not data:
        return 0.0
    total = sum(data)
    if total == 0:
        return 0.0
    ordered = sorted(data)
    count = len(ordered)
    weighted = sum((2 * index - count - 1) * value for index, value in enumerate(ordered, start=1))
    return max(0.0, weighted / (count * total))


def teacher_fairness(
    problem: Problem,
    solution: Solution,
    breakdown: CostBreakdown | None = None,
) -> pd.DataFrame:
    """Return per-teacher attributed penalty and load slots."""

    breakdown = breakdown if breakdown is not None else evaluate(problem, solution)
    load: dict[str, int] = {teacher_id: 0 for teacher_id in problem.teacher_ids}
    for idx, event in enumerate(problem.events):
        if event.teacher_id in load:
            load[event.teacher_id] += event.duration
    rows = []
    for teacher_id in problem.teacher_ids:
        teacher = problem.dataset.teachers[teacher_id]
        rows.append(
            {
                "teacher_id": teacher_id,
                "name": teacher.name,
                "rank": teacher.rank,
                "employment": teacher.employment,
                "penalty": float(breakdown.per_teacher.get(teacher_id, 0.0)),
                "load_slots": int(load.get(teacher_id, 0)),
            }
        )
    return pd.DataFrame(rows, columns=["teacher_id", "name", "rank", "employment", "penalty", "load_slots"])


def _group_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    values = [float(value) for value in frame["penalty"].tolist()]
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "max": 0.0, "max_mean_ratio": 0.0, "gini": 0.0}
    average = mean(values)
    maximum = max(values)
    return {
        "n": len(values),
        "mean": average,
        "median": median(values),
        "max": maximum,
        "max_mean_ratio": (maximum / average) if average > 0 else 0.0,
        "gini": gini(values),
    }


def fairness_summary(df: pd.DataFrame) -> dict:
    """Return overall and grouped (rank, employment) fairness statistics."""

    if df is None or df.empty:
        return {"overall": _group_summary(pd.DataFrame({"penalty": []})), "by_rank": {}, "by_employment": {}}
    result: dict = {"overall": _group_summary(df), "by_rank": {}, "by_employment": {}}
    for column in ("rank", "employment"):
        groups: dict[str, dict] = {}
        for key, frame in df.groupby(column, sort=True):
            groups[str(key)] = _group_summary(frame)
        result["by_rank" if column == "rank" else "by_employment"] = groups
    return result


__all__ = ["gini", "teacher_fairness", "fairness_summary"]
