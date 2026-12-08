"""Minimal-perturbation penalty and repair neighbourhoods."""

from __future__ import annotations

from typing import Sequence

from timetabler.constraints import move_effects
from timetabler.model import Move, Placement, Problem, Solution


def event_delta(problem: Problem, event_idx: int, baseline: Placement, new: Placement) -> int:
    """Return the visible-disruption cost of moving one event.

    Room-only changes are cheapest (1), same-day slot moves cost 2 and a day
    change costs 3, each plus one for every additional section a shared event
    affects.  The scale is the PRD's provisional assumption and lives here so it
    can be changed in one place after the advisor meeting.
    """

    if baseline == new:
        return 0
    slots_per_day = problem.config.slots_per_day
    if baseline[0] == new[0]:
        base = 1
    elif baseline[0] // slots_per_day == new[0] // slots_per_day:
        base = 2
    else:
        base = 3
    return base + max(0, len(problem.events[event_idx].section_ids) - 1)


class RepairPenalty:
    """Incrementally tracked ``lambda * sum(event_delta)`` repair penalty.

    It is deliberately outside ``evaluate``: the shared objective stays
    identical for GA, SA and repair, while this term compares a candidate
    timetable against the baseline that existed before a disruption.
    """

    def __init__(
        self,
        problem: Problem,
        baseline_placements: Sequence[Placement],
        lam: float,
        current_placements: Sequence[Placement],
    ) -> None:
        if len(baseline_placements) != len(problem.events):
            raise ValueError("baseline placements do not match the problem")
        if len(current_placements) != len(problem.events):
            raise ValueError("current placements do not match the problem")
        self.problem = problem
        self.lam = float(lam)
        self._baseline = tuple(tuple(placement) for placement in baseline_placements)
        self._current = [tuple(placement) for placement in current_placements]
        self._event_deltas = [
            event_delta(problem, index, self._baseline[index], self._current[index])
            for index in range(len(problem.events))
        ]
        self._raw = int(sum(self._event_deltas))

    def value(self) -> float:
        """Return the current weighted penalty total."""

        return self.lam * self._raw

    def perturbation(self) -> int:
        """Return the raw ``sum(event_delta)``, before the lambda weight."""

        return int(self._raw)

    def delta(self, problem: Problem, solution: Solution, move: Move) -> float:
        """Return the penalty change for ``move`` without mutating any state."""

        change = 0
        for index, placement in move_effects(problem, solution, move):
            old_delta = self._event_deltas[index]
            new_delta = event_delta(problem, index, self._baseline[index], placement)
            change += new_delta - old_delta
        return self.lam * change

    def apply(self, problem: Problem, solution: Solution, move: Move) -> None:
        """Update the tracked penalty after the solution has already moved.

        ``move_effects`` must not be called here: after ``apply_move_inplace`` a
        swap's two events have already exchanged placements, so recomputing the
        move would be wrong.  Reading the moved events' final placements from
        ``solution.placements`` is exact for every move kind.
        """

        indices: set[int] = set()
        if move.event_id in problem.event_index:
            indices.add(problem.event_index[move.event_id])
        if move.other_event_id is not None and move.other_event_id in problem.event_index:
            indices.add(problem.event_index[move.other_event_id])
        for index in sorted(indices):
            placement = tuple(solution.placements[index])
            old_delta = self._event_deltas[index]
            new_delta = event_delta(problem, index, self._baseline[index], placement)
            self._event_deltas[index] = new_delta
            self._current[index] = placement
            self._raw += new_delta - old_delta

    def snapshot(self) -> tuple[list[int], int, list[Placement]]:
        """Snapshot the incremental state for Level 2 transactional rollback."""

        return (list(self._event_deltas), int(self._raw), list(self._current))

    def restore(self, snapshot: tuple[list[int], int, list[Placement]]) -> None:
        """Restore a snapshot taken by :meth:`snapshot`."""

        event_deltas, raw, current = snapshot
        self._event_deltas = list(event_deltas)
        self._raw = int(raw)
        self._current = list(current)

    def recompute(self) -> int:
        """Return the from-scratch raw perturbation for tests/diagnostics."""

        return int(
            sum(
                event_delta(self.problem, index, self._baseline[index], placement)
                for index, placement in enumerate(self._current)
            )
        )


def _affected_context(
    problem: Problem,
    baseline_solution: Solution,
    affected: Sequence[int],
) -> tuple[set[str], set[str], set[str], set[int]]:
    teachers: set[str] = set()
    sections: set[str] = set()
    room_types: set[str] = set()
    days: set[int] = set()
    slots_per_day = problem.config.slots_per_day
    for index in affected:
        event = problem.events[index]
        teachers.add(event.teacher_id)
        sections.update(event.section_ids)
        room_types.add(event.room_type)
        days.add(baseline_solution.placements[index][0] // slots_per_day)
    return teachers, sections, room_types, days


def _day_distance(day: int, days: set[int]) -> int:
    return min(abs(day - target) for target in days)


def related_neighbourhood(
    problem: Problem,
    baseline_solution: Solution,
    affected: Sequence[int],
    days: int = 1,
) -> list[int]:
    """Return events sharing a teacher or section within the day window.

    This is the report metric's neighbourhood, not the Level 3 search space:
    including room type here would make the "about 10% moved" target
    meaningless.
    """

    affected_set = set(int(index) for index in affected)
    teachers, sections, _, affected_days = _affected_context(
        problem, baseline_solution, affected_set
    )
    slots_per_day = problem.config.slots_per_day
    related: list[int] = []
    for index, event in enumerate(problem.events):
        if index in affected_set:
            continue
        if event.teacher_id not in teachers and not set(event.section_ids).intersection(sections):
            continue
        day = baseline_solution.placements[index][0] // slots_per_day
        if _day_distance(day, affected_days) > days:
            continue
        related.append(index)
    return sorted(related, key=lambda index: problem.events[index].event_id)


def unlock_neighbourhood(
    problem: Problem,
    baseline_solution: Solution,
    affected: Sequence[int],
    days: int = 1,
    cap: int = 80,
) -> list[int]:
    """Return the ranked Level 3 movable neighbours, excluding ``A`` itself."""

    affected_set = set(int(index) for index in affected)
    teachers, sections, room_types, affected_days = _affected_context(
        problem, baseline_solution, affected_set
    )
    slots_per_day = problem.config.slots_per_day
    ranked: list[tuple[int, int, str, int]] = []
    for index, event in enumerate(problem.events):
        if index in affected_set:
            continue
        shares_teacher_or_section = (
            event.teacher_id in teachers or bool(set(event.section_ids).intersection(sections))
        )
        if not shares_teacher_or_section and event.room_type not in room_types:
            continue
        day = baseline_solution.placements[index][0] // slots_per_day
        distance = _day_distance(day, affected_days)
        if distance > days:
            continue
        priority = 0 if shares_teacher_or_section else 1
        ranked.append((priority, distance, event.event_id, index))
    ranked.sort()
    return [index for _, _, _, index in ranked[: max(0, int(cap))]]


__all__ = [
    "RepairPenalty",
    "event_delta",
    "related_neighbourhood",
    "unlock_neighbourhood",
]
