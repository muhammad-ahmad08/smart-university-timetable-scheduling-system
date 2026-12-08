"""Disruption model: what changed, how to apply it, and what it hits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from timetabler.data import Dataset, ValidationIssue, validate_dataset
from timetabler.model import Problem, Solution

DisruptionKind = Literal["teacher_unavailable", "room_closed"]


@dataclass(frozen=True)
class Disruption:
    """One external change to the timetable's legal domain.

    ``slots`` are sorted, unique flat weekly indices.  A disruption is a data
    fact, not a repair command: the engine decides whether a timetable can still
    exist and how few events must move.
    """

    kind: DisruptionKind
    entity_id: str
    slots: tuple[int, ...]
    label: str


@dataclass(frozen=True)
class DisruptionPreview:
    """Cheap view of the events a disruption hits before rebuilding domains."""

    affected_events: tuple[str, ...]
    count: int
    by_section: dict[str, int]
    by_teacher: dict[str, int]


def _resolve_slots(
    dataset: Dataset,
    *,
    days: Sequence[str] | None,
    periods: Sequence[int] | None,
    whole_week: bool,
) -> tuple[int, ...]:
    """Resolve the human-facing day/period selectors into flat slot indices."""

    config = dataset.config
    if whole_week:
        return tuple(range(config.total_slots))
    if days is None and periods is None:
        raise ValueError("specify days, periods, or whole_week=True")

    if days is None:
        day_indices = list(range(len(config.days)))
    else:
        day_indices = []
        for day in days:
            if day not in config.days:
                raise ValueError(f"unknown day {day!r}")
            day_indices.append(config.days.index(day))

    if periods is None:
        period_indices = list(range(config.slots_per_day))
    else:
        period_indices = []
        for period in periods:
            if isinstance(period, bool) or not isinstance(period, int):
                raise ValueError(f"period {period!r} is not an integer")
            if not 0 <= period < config.slots_per_day:
                raise ValueError(
                    f"period {period} is out of range 0..{config.slots_per_day - 1}"
                )
            period_indices.append(period)

    return tuple(
        sorted({config.flat_slot(day, period) for day in day_indices for period in period_indices})
    )


def _scope_label(
    *,
    days: Sequence[str] | None,
    periods: Sequence[int] | None,
    whole_week: bool,
) -> str:
    if whole_week:
        return "whole week"
    if days is None and periods is None:
        return "unspecified"
    parts: list[str] = []
    if days is not None:
        parts.append(", ".join(days))
    else:
        parts.append("every day")
    if periods is not None:
        parts.append("period " + ", ".join(str(period) for period in periods))
    return " ".join(parts)


def teacher_unavailable(
    dataset: Dataset,
    teacher_id: str,
    *,
    days: Sequence[str] | None = None,
    periods: Sequence[int] | None = None,
    whole_week: bool = False,
) -> Disruption:
    """Build a teacher-unavailability disruption with validated selectors."""

    if teacher_id not in dataset.teachers:
        raise ValueError(f"unknown teacher {teacher_id!r}")
    slots = _resolve_slots(dataset, days=days, periods=periods, whole_week=whole_week)
    teacher = dataset.teachers[teacher_id]
    return Disruption(
        "teacher_unavailable",
        teacher_id,
        slots,
        f"{teacher.name} ({teacher_id}) unavailable {_scope_label(days=days, periods=periods, whole_week=whole_week)}",
    )


def room_closed(
    dataset: Dataset,
    room_id: str,
    *,
    days: Sequence[str] | None = None,
    periods: Sequence[int] | None = None,
    whole_week: bool = False,
) -> Disruption:
    """Build a room-closure disruption with validated selectors."""

    if room_id not in dataset.rooms:
        raise ValueError(f"unknown room {room_id!r}")
    slots = _resolve_slots(dataset, days=days, periods=periods, whole_week=whole_week)
    return Disruption(
        "room_closed",
        room_id,
        slots,
        f"Room {room_id} closed {_scope_label(days=days, periods=periods, whole_week=whole_week)}",
    )


def apply_disruption(dataset: Dataset, disruption: Disruption) -> Dataset:
    """Return a new dataset with the disruption applied; never mutate the input.

    Availability and room dictionaries are copied explicitly.  Pydantic's
    ``model_copy`` is shallow, so reusing the original nested objects would let
    a later ``blocked`` or ``closed_slots`` write leak back into the baseline.
    """

    total_slots = dataset.config.total_slots
    for slot in disruption.slots:
        if not 0 <= slot < total_slots:
            raise ValueError(f"slot {slot} is outside 0..{total_slots - 1}")

    if disruption.kind == "teacher_unavailable":
        if disruption.entity_id not in dataset.teachers:
            raise ValueError(f"unknown teacher {disruption.entity_id!r}")
        availability = dict(dataset.availability)
        for slot in disruption.slots:
            availability[(disruption.entity_id, slot)] = "blocked"
        return dataset.model_copy(update={"availability": availability})

    if disruption.kind == "room_closed":
        if disruption.entity_id not in dataset.rooms:
            raise ValueError(f"unknown room {disruption.entity_id!r}")
        rooms = dict(dataset.rooms)
        room = rooms[disruption.entity_id]
        rooms[disruption.entity_id] = room.model_copy(
            update={"closed_slots": sorted(set(room.closed_slots).union(disruption.slots))}
        )
        return dataset.model_copy(update={"rooms": rooms})

    raise ValueError(f"unknown disruption kind {disruption.kind!r}")


def _occupied_slots(problem: Problem, start: int, duration: int) -> range:
    return range(start, min(start + duration, problem.config.total_slots))


def preview_disruption(
    problem: Problem,
    solution: Solution,
    disruption: Disruption,
) -> DisruptionPreview:
    """Return the current events a disruption hits without rebuilding domains."""

    disrupted = set(disruption.slots)
    affected: list[str] = []
    by_section: dict[str, int] = {}
    by_teacher: dict[str, int] = {}
    for index, event in enumerate(problem.events):
        start, room_idx = solution.placements[index]
        hits_slot = any(slot in disrupted for slot in _occupied_slots(problem, start, event.duration))
        if not hits_slot:
            continue
        if disruption.kind == "teacher_unavailable":
            hit = event.teacher_id == disruption.entity_id
        elif disruption.kind == "room_closed":
            hit = problem.room_ids[room_idx] == disruption.entity_id
        else:
            raise ValueError(f"unknown disruption kind {disruption.kind!r}")
        if not hit:
            continue
        affected.append(event.event_id)
        by_teacher[event.teacher_id] = by_teacher.get(event.teacher_id, 0) + 1
        for section_id in event.section_ids:
            by_section[section_id] = by_section.get(section_id, 0) + 1

    affected.sort()
    return DisruptionPreview(
        affected_events=tuple(affected),
        count=len(affected),
        by_section=dict(sorted(by_section.items())),
        by_teacher=dict(sorted(by_teacher.items())),
    )


def precheck(old_dataset: Dataset, new_dataset: Dataset) -> list[ValidationIssue]:
    """Return ERROR issues introduced by the disruption, ignoring old ones.

    A new feasibility ERROR means no timetable can exist, so repair can explain
    the problem instantly instead of spending its budget on a doomed search.
    """

    old_errors = {
        (issue.code, issue.entity_id)
        for issue in validate_dataset(old_dataset).issues
        if issue.level == "ERROR"
    }
    return [
        issue
        for issue in validate_dataset(new_dataset).issues
        if issue.level == "ERROR" and (issue.code, issue.entity_id) not in old_errors
    ]


__all__ = [
    "Disruption",
    "DisruptionPreview",
    "apply_disruption",
    "precheck",
    "preview_disruption",
    "room_closed",
    "teacher_unavailable",
]
