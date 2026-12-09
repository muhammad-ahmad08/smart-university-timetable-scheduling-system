"""Deterministic rule-based diagnosis of infeasible events (E7).

The rule order and thresholds are constants so the table caption can state
exactly how every category was produced.  Nothing here depends on randomness.
"""

from __future__ import annotations

from typing import Any

from timetabler.model import Problem

# Thresholds documented in the generated table caption.
SHARED_ELECTIVE_MAX_ROOMS = 4
LAB_SMALL_DOMAIN = 20
TIGHT_TEACHER_RATIO = 1.5
ROOM_SCARCITY_MAX_ROOMS = 2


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


def event_features(problem: Problem, event_id: str) -> dict[str, Any]:
    """Extract the features used by :func:`classify`."""

    event = problem.event_by_id[event_id]
    return {
        "event_id": event_id,
        "teacher_id": event.teacher_id,
        "shared_elective": len(event.section_ids) > 1,
        "is_lab_block": event.course_type == "lab" and event.duration == 3,
        "domain_size": len(problem.domains[event_id]),
        "teacher_availability_ratio": teacher_availability_ratio(problem, event.teacher_id),
        "suitable_rooms": suitable_rooms(problem, event_id),
    }


def classify(features: dict[str, Any]) -> str:
    """Return the first matching diagnosis category in the documented order."""

    if features.get("shared_elective") and int(features["suitable_rooms"]) <= SHARED_ELECTIVE_MAX_ROOMS:
        return "shared_elective_capacity"
    if features.get("is_lab_block") and int(features["domain_size"]) < LAB_SMALL_DOMAIN:
        return "lab_block_bottleneck"
    if float(features["teacher_availability_ratio"]) < TIGHT_TEACHER_RATIO:
        return "tight_teacher_availability"
    if int(features["suitable_rooms"]) <= ROOM_SCARCITY_MAX_ROOMS:
        return "room_scarcity"
    return "other"


def diagnose_event(problem: Problem, event_id: str) -> dict[str, Any]:
    """Return features plus the diagnosis category for one event."""

    features = event_features(problem, event_id)
    features["category"] = classify(features)
    return features


def diagnose_events(problem: Problem, event_ids: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Diagnose every supplied event id, preserving the input order."""

    return [diagnose_event(problem, event_id) for event_id in event_ids]


__all__ = [
    "LAB_SMALL_DOMAIN",
    "ROOM_SCARCITY_MAX_ROOMS",
    "SHARED_ELECTIVE_MAX_ROOMS",
    "TIGHT_TEACHER_RATIO",
    "classify",
    "diagnose_event",
    "diagnose_events",
    "event_features",
    "suitable_rooms",
    "teacher_availability_ratio",
]
