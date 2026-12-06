"""Problem construction and static indexes for the timetable model."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite, log10
from types import SimpleNamespace
from typing import Any

from timetabler.data import Dataset, TimetableConfig

from .domain import precompute_domains
from .events import Event, expand_events


@dataclass(frozen=True)
class Problem:
    """Validated input plus deterministic events, indexes and legal domains."""

    dataset: Dataset
    config: TimetableConfig
    events: tuple[Event, ...]
    event_by_id: dict[str, Event]
    room_ids: tuple[str, ...]
    room_index: dict[str, int]
    domains: dict[str, tuple[tuple[int, int], ...]]
    event_index: dict[str, int] = field(default_factory=dict)
    teacher_ids: tuple[str, ...] = ()
    teacher_index: dict[str, int] = field(default_factory=dict)
    section_ids: tuple[str, ...] = ()
    section_index: dict[str, int] = field(default_factory=dict)
    event_teacher: tuple[int, ...] = ()
    event_sections: tuple[tuple[int, ...], ...] = ()
    event_offering: tuple[int, ...] = ()
    domain_sets: tuple[frozenset[tuple[int, int]], ...] = ()
    hard_rules: tuple[Any, ...] = ()
    teacher_active_days: tuple[int, ...] = ()
    teacher_active_day_indices: tuple[tuple[int, ...], ...] = ()
    teacher_has_preferences: tuple[bool, ...] = ()
    soft_norms: dict[str, float] = field(default_factory=dict)


class ProblemBuildError(ValueError):
    """Raised when source data cannot be represented by Spec 2 events."""


def build_problem(dataset: Dataset, hard_rules: tuple[Any, ...] = ()) -> Problem:
    """Build deterministic indices and legal domains from a validated dataset."""

    for offering in dataset.offerings:
        course = dataset.courses[offering.course_id]
        if sum(course.session_lengths) != course.weekly_contact_slots:
            raise ProblemBuildError(
                f"course {course.course_id!r}: session lengths do not sum to "
                f"weekly_contact_slots ({course.weekly_contact_slots})"
            )
    events = expand_events(dataset)
    room_ids = tuple(sorted(dataset.rooms))
    room_index = {room_id: idx for idx, room_id in enumerate(room_ids)}
    domain_context = SimpleNamespace(
        dataset=dataset,
        config=dataset.config,
        events=events,
        room_ids=room_ids,
        room_index=room_index,
        hard_rules=tuple(hard_rules),
    )
    domains = precompute_domains(dataset, events, room_ids, hard_rules, domain_context)
    teacher_ids = tuple(sorted(dataset.teachers))
    section_ids = tuple(sorted(dataset.sections))
    offering_ids = tuple(sorted(o.offering_id for o in dataset.offerings))
    teacher_index = {key: i for i, key in enumerate(teacher_ids)}
    section_index = {key: i for i, key in enumerate(section_ids)}
    offering_index = {key: i for i, key in enumerate(offering_ids)}

    active_day_indices = tuple(
        tuple(
            day
            for day in range(len(dataset.config.days))
            if any(
                dataset.status_for(teacher_id, day * dataset.config.slots_per_day + period)
                != "blocked"
                for period in range(dataset.config.slots_per_day)
            )
        )
        for teacher_id in teacher_ids
    )
    teacher_active_days = tuple(len(active) for active in active_day_indices)
    teacher_has_preferences = tuple(
        any(
            dataset.status_for(teacher_id, slot) == "preferred"
            for slot in range(dataset.config.total_slots)
        )
        for teacher_id in teacher_ids
    )
    total_teacher_cells = sum(event.duration for event in events)
    total_section_cells = sum(event.duration * len(event.section_ids) for event in events)
    events_by_section = {
        sid: sum(sid in event.section_ids for event in events) for sid in section_ids
    }
    demand_norm = sum(
        demand.weight
        * (len(dataset.config.days) if demand.rule_type in {"no_first_slot", "no_last_slot"} else 1)
        for demand in dataset.student_demands
    )
    teacher_demand = {tid: 0 for tid in teacher_ids}
    for event in events:
        teacher_demand[event.teacher_id] += event.duration
    s6_norm = sum(
        2 * teacher_demand[tid] * (1 - 1 / active_days)
        for tid, active_days in zip(teacher_ids, teacher_active_days)
        if active_days > 1
    )
    norms = {
        "S1": len(section_ids) * len(dataset.config.days) * max(0, dataset.config.slots_per_day - 2),
        "S2": total_teacher_cells + total_section_cells,
        "S3": total_teacher_cells,
        "S4": sum(max(0, len(dataset.courses[o.course_id].session_lengths) - 1) for o in dataset.offerings),
        "S5": sum(2 * max(0, count - 1) for count in events_by_section.values()),
        "S6": s6_norm,
        "S7": sum(event.course_type == "lecture" for event in events),
        "S8": len(events),
        "S9": len(events),
        "S10": demand_norm,
        "S11": len(events),
    }
    return Problem(
        dataset=dataset,
        config=dataset.config,
        events=events,
        event_by_id={event.event_id: event for event in events},
        room_ids=room_ids,
        room_index=room_index,
        domains=domains,
        event_index={event.event_id: i for i, event in enumerate(events)},
        teacher_ids=teacher_ids,
        teacher_index=teacher_index,
        section_ids=section_ids,
        section_index=section_index,
        event_teacher=tuple(teacher_index[event.teacher_id] for event in events),
        event_sections=tuple(tuple(section_index[sid] for sid in event.section_ids) for event in events),
        event_offering=tuple(offering_index[event.offering_id] for event in events),
        domain_sets=tuple(frozenset(domains[event.event_id]) for event in events),
        hard_rules=tuple(hard_rules),
        teacher_active_days=teacher_active_days,
        teacher_active_day_indices=active_day_indices,
        teacher_has_preferences=teacher_has_preferences,
        soft_norms=norms,
    )


def problem_stats(problem: Problem) -> dict[str, Any]:
    """Return deterministic scale, domain-tightness, and room-pressure metrics."""

    sizes = [len(problem.domains[event.event_id]) for event in problem.events]
    product_log = sum(log10(size) for size in sizes if size)
    room_pressure: dict[str, dict[str, float]] = {}
    for room_type in ("lecture", "lab"):
        demanded = sum(e.duration for e in problem.events if e.room_type == room_type)
        all_capacity = sum(
            problem.config.total_slots for r in problem.dataset.rooms.values() if r.type == room_type
        )
        large_capacity = sum(
            problem.config.total_slots
            for r in problem.dataset.rooms.values()
            if r.type == room_type and r.capacity >= 50
        )
        room_pressure[room_type] = {
            "demanded_cells": demanded,
            "capacity_cells": all_capacity,
            "capacity_50_plus_cells": large_capacity,
        }
    tightness: dict[str, int] = {}
    for size in sizes:
        bucket = "1" if size == 1 else "2-5" if size <= 5 else "6-20" if size <= 20 else "21+"
        tightness[bucket] = tightness.get(bucket, 0) + 1
    return {
        "event_count": len(problem.events),
        "domain_min": min(sizes, default=0),
        "domain_mean": sum(sizes) / len(sizes) if sizes else 0.0,
        "domain_max": max(sizes, default=0),
        "log10_search_space": product_log,
        "room_pressure": room_pressure,
        "domain_tightness": tightness,
        "shared_elective_events": sum(len(e.section_ids) > 1 for e in problem.events),
        "three_slot_lab_events": sum(e.course_type == "lab" and e.duration == 3 for e in problem.events),
    }


def reweight(problem: Problem, weights: dict[str, float]) -> Problem:
    """Return a problem sharing model/domain data but using the supplied weights."""

    unknown = set(weights).difference(f"S{i}" for i in range(1, 12))
    invalid = [key for key, value in weights.items() if not isfinite(value) or value < 0]
    if unknown or invalid:
        raise ValueError(
            f"invalid soft weights; unknown={sorted(unknown)}, "
            f"negative/non-finite={sorted(invalid)}"
        )
    merged = dict(problem.config.weights)
    merged.update(weights)
    return replace(problem, config=problem.config.model_copy(update={"weights": merged}))
