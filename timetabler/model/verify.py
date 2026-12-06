"""Independent, full timetable checker (does not trust domains or caches)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

from timetabler.data import Dataset

from .events import Event
from .problem import Problem
from .solution import Solution


@dataclass(frozen=True)
class Violation:
    """One hard-constraint incident, including a slot when applicable."""

    constraint_id: str
    event_ids: tuple[str, ...]
    slot: int | None
    detail: str


@dataclass(frozen=True)
class VerificationReport:
    """Result from the independent full verifier."""

    hard_violations: int
    violations: list[Violation]
    is_feasible: bool


def _violation(constraint_id: str, event_ids: tuple[str, ...], slot: int | None, detail: str) -> Violation:
    return Violation(constraint_id, event_ids, slot, detail)


def verify(problem: Problem, solution: Solution) -> VerificationReport:
    """Recheck timetable structure, placement legality and clashes from scratch."""

    violations: list[Violation] = []
    events = problem.events
    placements = solution.placements
    if len(placements) != len(events):
        violations.append(_violation("STRUCT", (), None, f"expected {len(events)} placements, got {len(placements)}"))

    usable = min(len(events), len(placements))
    valid_entries: list[tuple[Event, int, int, tuple[int, ...]]] = []
    placement_rejections: list[Violation] = []
    total_slots = problem.config.total_slots
    for event, placement in zip(events[:usable], placements[:usable]):
        if not isinstance(placement, (tuple, list)) or len(placement) != 2:
            violations.append(_violation("STRUCT", (event.event_id,), None, "placement must be (start_slot, room_idx)"))
            continue
        start, room_idx = placement
        if not isinstance(start, int) or not 0 <= start < total_slots:
            violations.append(_violation("STRUCT", (event.event_id,), None, f"start slot {start!r} is out of range"))
            continue
        if not isinstance(room_idx, int) or not 0 <= room_idx < len(problem.room_ids):
            violations.append(_violation("STRUCT", (event.event_id,), None, f"room index {room_idx!r} is out of range"))
            continue
        slots = tuple(range(start, min(start + event.duration, total_slots)))
        room = problem.dataset.rooms[problem.room_ids[room_idx]]
        if start % problem.config.slots_per_day + event.duration > problem.config.slots_per_day:
            violations.append(_violation("H9", (event.event_id,), None, "event crosses a day boundary"))
        for slot in slots:
            if problem.dataset.status_for(event.teacher_id, slot) == "blocked":
                violations.append(_violation("H3", (event.event_id,), slot, "teacher is blocked"))
            if slot in room.closed_slots:
                violations.append(_violation("H6", (event.event_id,), slot, "room is closed"))
            if problem.config.friday_break_is_hard and slot in problem.config.friday_break_slots:
                violations.append(_violation("H10", (event.event_id,), slot, "event overlaps hard Friday break"))
        audience = sum(problem.dataset.sections[sid].size for sid in event.section_ids)
        if room.capacity < audience:
            violations.append(_violation("H5", (event.event_id,), None, f"room capacity {room.capacity} is below audience {audience}"))
        course = problem.dataset.courses[event.course_id]
        if room.type != course.type:
            violations.append(_violation("H6", (event.event_id,), None, f"room type {room.type} does not match course type {course.type}"))
        for rule in problem.hard_rules:
            if not rule.placement_ok(problem, event, start, room_idx):
                placement_rejections.append(_violation("H10", (event.event_id,), None, f"placement rejected by {rule.name}"))
        valid_entries.append((event, start, room_idx, slots))

    # Reconstruct the offering/session invariant directly from the source data.
    events_by_offering: dict[str, list[Event]] = {}
    for event in events:
        events_by_offering.setdefault(event.offering_id, []).append(event)
    for offering in problem.dataset.offerings:
        expected = problem.dataset.courses[offering.course_id].session_lengths
        actual = sorted(events_by_offering.get(offering.offering_id, []), key=lambda e: e.session_index)
        if [event.duration for event in actual] != expected or sum(e.duration for e in actual) != problem.dataset.courses[offering.course_id].weekly_contact_slots:
            violations.append(_violation("H8", tuple(e.event_id for e in actual), None, f"offering {offering.offering_id} session expansion is invalid"))

    # Pairwise checks intentionally do not use occupancy tables from constraints/.
    valid_entries.sort(key=lambda entry: problem.event_index.get(entry[0].event_id, 0))
    for (left, left_start, left_room, left_slots), (right, right_start, right_room, right_slots) in combinations(valid_entries, 2):
        overlap = sorted(set(left_slots).intersection(right_slots))
        if not overlap:
            continue
        shared_sections = sorted(set(left.section_ids).intersection(right.section_ids))
        for slot in overlap:
            if left.teacher_id == right.teacher_id:
                violations.append(_violation("H1", (left.event_id, right.event_id), slot, f"teacher {left.teacher_id} is double-booked"))
            if left_room == right_room:
                violations.append(_violation("H2", (left.event_id, right.event_id), slot, f"room {problem.room_ids[left_room]} is double-booked"))
            for section_id in shared_sections:
                violations.append(_violation("H4", (left.event_id, right.event_id), slot, f"section {section_id} is double-booked"))

    placement_list = list(placements)
    counted_rule_violations: list[Violation] = []
    for rule in problem.hard_rules:
        for violation in rule.violations(problem, placement_list):
            if isinstance(violation, Violation):
                counted_rule_violations.append(violation)
            else:
                counted_rule_violations.append(_violation("H10", (), None, str(violation)))
    violations.extend(counted_rule_violations)
    covered_events = {
        event_id
        for violation in counted_rule_violations
        if violation.constraint_id == "H10"
        for event_id in violation.event_ids
    }
    violations.extend(
        rejection for rejection in placement_rejections
        if not any(event_id in covered_events for event_id in rejection.event_ids)
    )
    count = len(violations)
    return VerificationReport(count, violations, count == 0)
