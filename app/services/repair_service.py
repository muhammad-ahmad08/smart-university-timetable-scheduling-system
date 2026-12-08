"""Re-schedule service: forms -> Spec 5 disruptions and display tables.

No repair logic lives here; the service only validates UI selections, calls the
Spec 5 engine and reshapes its result for the page.
"""

from __future__ import annotations

import pandas as pd

from timetabler.data import ValidationIssue
from timetabler.model import Problem, Solution
from timetabler.repair import (
    Disruption,
    DisruptionPreview,
    RepairResult,
    diff_rows,
    preview_disruption,
    repair,
    room_closed,
    teacher_unavailable,
)


def build_disruption(
    problem: Problem,
    kind: str,
    entity_id: str,
    scope: str,
    days: list[str] | None,
    periods: list[int] | None,
) -> Disruption:
    """Validate a UI declaration and build a Spec 5 disruption.

    ``periods`` are zero-based UI indices; the page converts its 1-based labels.
    """

    if not entity_id:
        raise ValueError("choose an entity")
    if kind not in {"teacher_unavailable", "room_closed"}:
        raise ValueError("kind must be 'teacher_unavailable' or 'room_closed'")
    if scope not in {"whole_week", "days", "days_periods"}:
        raise ValueError("scope must be whole_week, days or days_periods")
    whole_week = scope == "whole_week"
    use_days = None if whole_week else list(days or [])
    use_periods = list(periods or []) if scope == "days_periods" else None
    if not whole_week and not use_days:
        raise ValueError("choose at least one day")
    if scope == "days_periods" and not use_periods:
        raise ValueError("choose at least one period")
    if kind == "teacher_unavailable":
        return teacher_unavailable(problem.dataset, entity_id, days=use_days, periods=use_periods, whole_week=whole_week)
    return room_closed(problem.dataset, entity_id, days=use_days, periods=use_periods, whole_week=whole_week)


def preview(problem: Problem, solution: Solution, disruption: Disruption) -> DisruptionPreview:
    """Return the Spec 5 preview for the declaration without rebuilding domains."""
    return preview_disruption(problem, solution, disruption)


def run_repair(problem: Problem, solution: Solution, disruption: Disruption, params: dict | None, seed: int) -> RepairResult:
    """Delegate the selected disruption to the Spec 5 repair engine."""
    return repair(problem, solution, disruption, params=params, seed=seed)


def result_tables(result: RepairResult) -> dict:
    """Return exact-column tables for the Re-schedule page and its exports."""

    changes = pd.DataFrame(diff_rows(result.changes), columns=[
        "event_id", "course_id", "sections", "teacher_id", "old_day", "old_period",
        "old_room", "new_day", "new_period", "new_room", "change_kind", "delta", "level", "reason",
    ])
    unplaceable_rows = []
    for item in result.unplaceable:
        explanation = item.explanation
        unplaceable_rows.append(
            {
                "event_id": item.event_id,
                "reason": item.reason,
                "total_candidates": explanation.total_candidates if explanation else None,
                "remaining": explanation.remaining if explanation else None,
                "removed_by": dict(explanation.removed_by) if explanation else {},
            }
        )
    metrics = {
        "status": result.status,
        "level_reached": result.level_reached,
        "moved_count": result.moved_count,
        "moved_fraction": result.moved_fraction,
        "perturbation": result.perturbation,
        "soft_before": result.soft_before,
        "soft_after": result.soft_after,
        "delta_soft": result.delta_soft,
        "runtime_s": result.runtime_s,
        "evaluations": result.evaluations,
        "warnings": result.warnings,
        "suggested_action": result.suggested_action,
    }
    return {
        "changes": changes,
        "unplaceable": pd.DataFrame(unplaceable_rows),
        "metrics": metrics,
        "issues": pd.DataFrame([issue.model_dump() for issue in result.issues]),
    }


def issues_frame(issues: list[ValidationIssue]) -> pd.DataFrame:
    """Render pre-check issues using the fixed validation-column order."""
    columns = ["level", "code", "file", "row", "field", "entity_id", "message", "suggested_fix"]
    return pd.DataFrame([issue.model_dump() for issue in issues], columns=columns)


__all__ = ["build_disruption", "issues_frame", "preview", "result_tables", "run_repair"]
