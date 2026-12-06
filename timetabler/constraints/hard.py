"""Counted hard constraints and the optional departmental-rule protocol."""

from __future__ import annotations

from typing import Protocol, TYPE_CHECKING, Any

if TYPE_CHECKING:
    from timetabler.model.events import Event
    from timetabler.model.problem import Problem
    from timetabler.model.solution import Placement


class HardRule(Protocol):
    """Optional H10 rule with domain filtering and full-solution checking."""

    name: str

    def placement_ok(self, problem: Problem, event: Event, start: int, room_idx: int) -> bool: ...

    def violations(self, problem: Problem, placements: list[Placement]) -> list[Any]: ...


class MaxDailySlotsRule:
    """Example optional rule enforcing each teacher's configured daily limit."""

    name = "H10_max_daily_slots"

    def placement_ok(self, problem: Problem, event: Event, start: int, room_idx: int) -> bool:
        del problem, event, start, room_idx
        return True

    def violations(self, problem: Problem, placements: list[Placement]) -> list[Any]:
        from timetabler.model.verify import Violation

        counts: dict[tuple[str, int], tuple[int, list[str]]] = {}
        for event, (start, _) in zip(problem.events, placements):
            day = start // problem.config.slots_per_day
            key = (event.teacher_id, day)
            count, ids = counts.get(key, (0, []))
            counts[key] = (count + event.duration, [*ids, event.event_id])
        violations = []
        for (teacher_id, day), (count, ids) in sorted(counts.items()):
            limit = problem.dataset.teachers[teacher_id].max_daily_slots
            if count > limit:
                violations.append(
                    Violation(
                        constraint_id="H10",
                        event_ids=tuple(ids),
                        slot=day * problem.config.slots_per_day,
                        detail=f"teacher {teacher_id} has {count} daily slots (limit {limit})",
                    )
                )
        return violations
