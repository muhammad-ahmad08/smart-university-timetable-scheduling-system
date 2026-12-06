"""Deterministic expansion of teaching commitments into schedulable events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from timetabler.data import Dataset


@dataclass(frozen=True)
class Event:
    """One indivisible meeting to be placed on the weekly timetable."""

    event_id: str
    offering_id: str
    course_id: str
    section_ids: tuple[str, ...]
    teacher_id: str
    session_index: int
    duration: int
    audience_size: int
    room_type: Literal["lecture", "lab"]
    course_type: Literal["lecture", "lab"]


def expand_events(dataset: Dataset) -> tuple[Event, ...]:
    """Expand offerings in a stable order so placement indices never drift."""

    events: list[Event] = []
    for offering in sorted(dataset.offerings, key=lambda item: item.offering_id):
        course = dataset.courses[offering.course_id]
        lengths = course.session_lengths
        if sum(lengths) != course.weekly_contact_slots:
            raise ValueError(
                f"course {course.course_id!r} session lengths do not match "
                "weekly_contact_slots"
            )
        audience_size = sum(dataset.sections[sid].size for sid in offering.section_ids)
        for session_index, duration in enumerate(lengths, start=1):
            events.append(
                Event(
                    event_id=f"{offering.offering_id}-S{session_index}",
                    offering_id=offering.offering_id,
                    course_id=course.course_id,
                    section_ids=tuple(offering.section_ids),
                    teacher_id=offering.teacher_id,
                    session_index=session_index,
                    duration=duration,
                    audience_size=audience_size,
                    room_type=course.type,
                    course_type=course.type,
                )
            )
    return tuple(events)
