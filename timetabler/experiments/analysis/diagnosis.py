"""Deterministic rule-based diagnosis of infeasible events (E7).

The rule order and thresholds are constants so the table caption can state
exactly how every category was produced.  Nothing here depends on randomness.
"""

from __future__ import annotations

from typing import Any

from timetabler.model import Problem

# Thresholds documented in the generated table caption.
SHARED_ELECTIVE_MAX_ROOMS = 4
LAB_SMALL_DOMAIN = 80
TIGHT_TEACHER_RATIO = 2.0
ROOM_SCARCITY_MAX_ROOMS = 4
ROOM_CLASS_PRESSURE_THRESHOLD = 0.90
PEAK_CLASH_PERIODS = (2, 3)
CAPACITY_CLASS_BOUNDARY = 30


def room_class_utilization(problem: Problem, room_type: str) -> float:
    """Demanded event slots / room slots for a room type in this dataset."""

    demanded = sum(
        event.duration for event in problem.events if event.room_type == room_type
    )
    rooms = [room for room in problem.dataset.rooms.values() if room.type == room_type]
    available = sum(
        max(0, problem.config.total_slots - len(set(room.closed_slots))) for room in rooms
    )
    return demanded / available if available else float("inf")


def suitable_rooms(problem: Problem, event_id: str) -> int:
    """Count rooms that match the event's type and capacity."""

    event = problem.event_by_id[event_id]
    return sum(
        1
        for room in problem.dataset.rooms.values()
        if room.type == event.room_type and room.capacity >= event.audience_size
    )


def teacher_availability_ratio(problem: Problem, teacher_id: str) -> float:
    """Weekly available slots divided by the teacher's demanded contact slots."""

    demanded = sum(event.duration for event in problem.events if event.teacher_id == teacher_id)
    if demanded <= 0:
        return float("inf")
    available = sum(
        1
        for slot in range(problem.config.total_slots)
        if problem.dataset.status_for(teacher_id, slot) != "blocked"
    )
    return available / demanded


def event_features(
    problem: Problem, event_id: str, clash_slot: int | None = None
) -> dict[str, Any]:
    """Extract the features used by :func:`classify`."""

    event = problem.event_by_id[event_id]
    capacity_class = (
        str(CAPACITY_CLASS_BOUNDARY)
        if event.audience_size <= CAPACITY_CLASS_BOUNDARY
        else str(max((room.capacity for room in problem.dataset.rooms.values() if room.type == event.room_type), default=event.audience_size))
    )
    if clash_slot is not None:
        clash_day_index, clash_period_index = problem.config.day_period(clash_slot)
        clash_day = problem.config.days[clash_day_index]
        clash_period = problem.config.slot_labels[clash_period_index]
    else:
        clash_day_index = clash_period_index = None
        clash_day = clash_period = None
    return {
        "event_id": event_id,
        "teacher_id": event.teacher_id,
        "room_type": event.room_type,
        "audience_size": int(event.audience_size),
        "capacity_class": capacity_class,
        "shared_elective": len(event.section_ids) > 1,
        "is_lab_block": event.course_type == "lab" and event.duration == 3,
        "domain_size": len(problem.domains[event_id]),
        "teacher_availability_ratio": teacher_availability_ratio(problem, event.teacher_id),
        "suitable_rooms": suitable_rooms(problem, event_id),
        "room_class_utilization": room_class_utilization(problem, event.room_type),
        "clash_slot": clash_slot,
        "clash_day": clash_day,
        "clash_day_index": clash_day_index,
        "clash_period": clash_period,
        "clash_period_index": clash_period_index,
    }


def classify(features: dict[str, Any]) -> str:
    """Return the first matching diagnosis category in the documented order."""

    if features.get("shared_elective") and int(features["suitable_rooms"]) <= SHARED_ELECTIVE_MAX_ROOMS:
        return "shared_elective_capacity"
    if features.get("is_lab_block") and int(features["domain_size"]) < LAB_SMALL_DOMAIN:
        return "lab_block_bottleneck"
    if float(features["teacher_availability_ratio"]) <= TIGHT_TEACHER_RATIO:
        return "tight_teacher_availability"
    if int(features["suitable_rooms"]) <= ROOM_SCARCITY_MAX_ROOMS:
        return "room_scarcity"
    if float(features.get("room_class_utilization", 0.0)) > ROOM_CLASS_PRESSURE_THRESHOLD:
        return "room_class_pressure"
    if features.get("clash_period_index") in PEAK_CLASH_PERIODS:
        return "peak_slot_clash"
    return "other"


def diagnose_event(
    problem: Problem, event_id: str, clash_slot: int | None = None
) -> dict[str, Any]:
    """Return features plus the diagnosis category for one event."""

    features = event_features(problem, event_id, clash_slot=clash_slot)
    features["category"] = classify(features)
    return features


def diagnose_events(problem: Problem, event_ids: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Diagnose every supplied event id, preserving the input order."""

    return [diagnose_event(problem, event_id) for event_id in event_ids]


__all__ = [
    "CAPACITY_CLASS_BOUNDARY",
    "LAB_SMALL_DOMAIN",
    "PEAK_CLASH_PERIODS",
    "ROOM_SCARCITY_MAX_ROOMS",
    "ROOM_CLASS_PRESSURE_THRESHOLD",
    "SHARED_ELECTIVE_MAX_ROOMS",
    "TIGHT_TEACHER_RATIO",
    "classify",
    "diagnose_event",
    "diagnose_events",
    "event_features",
    "room_class_utilization",
    "suitable_rooms",
    "teacher_availability_ratio",
]
