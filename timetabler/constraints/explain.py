"""Explain why one event contributes to the objective (Spec 6 addition).

The GUI needs to answer "why is this class expensive?" without inventing
numbers.  Only S3, S7, S8, S9 and S11 are separable per event, so those get
exact weighted contributions.  Hard clashes are reported as incidents.  The
remaining soft terms belong to a section-day, teacher-day or offering, so they
are described as context with ``amount=None`` rather than being attributed
falsely to a single event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from timetabler.constraints.soft import SEPARABLE_TERMS, evaluate_soft, separable_soft_raw

if TYPE_CHECKING:
    from timetabler.model import Problem, Solution


@dataclass(frozen=True)
class PenaltyNote:
    """One human-readable explanation for an event's cost contribution."""

    term: str
    kind: Literal["hard", "exact", "context"]
    amount: float | None
    message: str
    related_events: tuple[str, ...] = ()


def _slots(problem: "Problem", start: int, duration: int) -> range:
    return range(start, min(start + duration, problem.config.total_slots))


def _occupied_periods(problem: "Problem", solution: "Solution", predicate) -> set[int]:
    periods: set[int] = set()
    for event, (start, _room) in zip(problem.events, solution.placements):
        if predicate(event):
            periods.update(slot % problem.config.slots_per_day for slot in _slots(problem, start, event.duration))
    return periods


def _hard_notes(problem: "Problem", solution: "Solution", event_idx: int) -> list[PenaltyNote]:
    event = problem.events[event_idx]
    start, room_idx = solution.placements[event_idx]
    occupied = set(_slots(problem, start, event.duration))
    notes: list[PenaltyNote] = []
    for other_idx, other in enumerate(problem.events):
        if other_idx == event_idx:
            continue
        other_start, other_room = solution.placements[other_idx]
        overlapping = sorted(occupied.intersection(_slots(problem, other_start, other.duration)))
        if not overlapping:
            continue
        for slot in overlapping:
            day_idx, period = problem.config.day_period(slot)
            at = f" at {problem.config.days[day_idx]} {problem.config.slot_labels[period]}"
            if other.teacher_id == event.teacher_id:
                notes.append(
                    PenaltyNote(
                        "H1",
                        "hard",
                        1.0,
                        f"Teacher {event.teacher_id} is double-booked with {other.event_id}{at}.",
                        (other.event_id,),
                    )
                )
            if other_room == room_idx:
                notes.append(
                    PenaltyNote(
                        "H2",
                        "hard",
                        1.0,
                        f"Room {problem.room_ids[room_idx]} is double-booked with {other.event_id}{at}.",
                        (other.event_id,),
                    )
                )
            shared = set(other.section_ids).intersection(event.section_ids)
            if shared:
                notes.append(
                    PenaltyNote(
                        "H4",
                        "hard",
                        1.0,
                        f"Section(s) {', '.join(sorted(shared))} are double-booked with {other.event_id}{at}.",
                        (other.event_id,),
                    )
                )
    for rule in problem.hard_rules:
        for violation in rule.violations(problem, list(solution.placements)):
            if event.event_id in violation.event_ids:
                related = tuple(sorted(set(violation.event_ids) - {event.event_id}))
                notes.append(
                    PenaltyNote("H10", "hard", 1.0, violation.detail or "Departmental rule violation.", related)
                )
    return notes


def _exact_notes(problem: "Problem", solution: "Solution", event_idx: int) -> list[PenaltyNote]:
    placement = solution.placements[event_idx]
    raw = separable_soft_raw(problem, event_idx, placement)
    notes: list[PenaltyNote] = []
    messages = {
        "S3": "teacher time-preference cost",
        "S7": "theory event at the end of the day",
        "S8": "Friday prayer-break overlap",
        "S9": "reserved departmental block overlap",
        "S11": "under-used room capacity",
    }
    for term in SEPARABLE_TERMS:
        value = float(raw.get(term, 0.0))
        if value <= 0:
            continue
        norm = problem.soft_norms.get(term, 0.0)
        way = problem.config.weights.get(term, 0.0)
        amount = (value / norm * way) if norm > 0 else 0.0
        if amount <= 0:
            continue
        notes.append(
            PenaltyNote(
                term,
                "exact",
                float(amount),
                f"{messages[term]} contributes {amount:.3f} (raw {value:.3f}).",
            )
        )
    return notes


def _periods_for(problem: "Problem", solution: "Solution", event_idx: int) -> set[int]:
    start, _room = solution.placements[event_idx]
    return {slot % problem.config.slots_per_day for slot in _slots(problem, start, problem.events[event_idx].duration)}


def _day_for(problem: "Problem", solution: "Solution", event_idx: int) -> int:
    start, _room = solution.placements[event_idx]
    return start // problem.config.slots_per_day


def _max_run_containing(periods: set[int], target: set[int]) -> int:
    if not periods:
        return 0
    ordered = sorted(periods)
    runs: list[list[int]] = []
    current = [ordered[0]]
    for period in ordered[1:]:
        if period == current[-1] + 1:
            current.append(period)
        else:
            runs.append(current)
            current = [period]
    runs.append(current)
    for run in runs:
        if target.intersection(run):
            return len(run)
    return 0


def _context_notes(problem: "Problem", solution: "Solution", event_idx: int) -> list[PenaltyNote]:
    event = problem.events[event_idx]
    day = _day_for(problem, solution, event_idx)
    periods = problem.config.slots_per_day
    day_name = problem.config.days[day]
    _raw, teacher_raw, section_raw = evaluate_soft(problem, solution)
    notes: list[PenaltyNote] = []

    # S1: idle gaps inside the section/day span that contains this event.
    for section_id in event.section_ids:
        section_periods = _occupied_periods(
            problem,
            solution,
            lambda other, sid=section_id, d=day: sid in other.section_ids
            and any(slot // periods == d for slot in _slots(problem, *solution.placements[problem.event_index[other.event_id]])),
        )
        if len(section_periods) > 1:
            gap = max(section_periods) - min(section_periods) + 1 - len(section_periods)
            if gap > 0 and section_raw.get(section_id, {}).get("S1", 0.0) > 0:
                notes.append(
                    PenaltyNote(
                        "S1",
                        "context",
                        None,
                        f"Section {section_id} has a {gap}-period gap on {day_name}; this class is part of that day.",
                    )
                )

    # S2: this event sits inside a longer-than-three run for its teacher or a section.
    teacher_periods = _occupied_periods(
        problem, solution, lambda other: other.teacher_id == event.teacher_id
        and any(slot // periods == day for slot in _slots(problem, *solution.placements[problem.event_index[other.event_id]]))
    )
    run = _max_run_containing(teacher_periods, _periods_for(problem, solution, event_idx))
    if run > 3 and teacher_raw.get(event.teacher_id, {}).get("S2", 0.0) > 0:
        notes.append(
            PenaltyNote(
                "S2",
                "context",
                None,
                f"Teacher {event.teacher_id} has a {run}-period run on {day_name}; this class is in it.",
            )
        )
    for section_id in event.section_ids:
        section_periods = _occupied_periods(
            problem, solution, lambda other, sid=section_id: sid in other.section_ids
            and any(slot // periods == day for slot in _slots(problem, *solution.placements[problem.event_index[other.event_id]]))
        )
        run = _max_run_containing(section_periods, _periods_for(problem, solution, event_idx))
        if run > 3 and section_raw.get(section_id, {}).get("S2", 0.0) > 0:
            notes.append(
                PenaltyNote(
                    "S2",
                    "context",
                    None,
                    f"Section {section_id} has a {run}-period run on {day_name}; this class is in it.",
                )
            )

    # S4: another session of the same offering already occupies this day.
    siblings = [
        other_idx
        for other_idx, other in enumerate(problem.events)
        if other.offering_id == event.offering_id and other_idx != event_idx
    ]
    same_day = [problem.events[idx].event_id for idx in siblings if _day_for(problem, solution, idx) == day]
    if same_day:
        notes.append(
            PenaltyNote(
                "S4",
                "context",
                None,
                f"Offering {event.offering_id} already has session(s) on {day_name}: {', '.join(same_day)}.",
                tuple(same_day),
            )
        )

    # S5: a building change immediately before or after this class for a section.
    for section_id in event.section_ids:
        entries = []
        for other_idx, other in enumerate(problem.events):
            if section_id not in other.section_ids:
                continue
            other_start, other_room = solution.placements[other_idx]
            room = problem.dataset.rooms[problem.room_ids[other_room]]
            entries.append((other_start, other_start + other.duration, room.building, other.event_id))
        entries.sort()
        for left in entries:
            for right in entries:
                if (
                    left[0] < right[0]
                    and left[1] == right[0]
                    and left[0] // periods == right[0] // periods
                    and left[2] != right[2]
                    and event.event_id in {left[3], right[3]}
                ):
                    notes.append(
                        PenaltyNote(
                            "S5",
                            "context",
                            None,
                            f"Section {section_id} changes building between {left[3]} ({left[2]}) and {right[3]} ({right[2]}).",
                            (left[3], right[3]),
                        )
                    )

    # S6: the teacher's load that day differs from their mean over active days.
    active = problem.teacher_active_day_indices[problem.teacher_index[event.teacher_id]]
    if len(active) > 1:
        loads = [0] * len(problem.config.days)
        for other_idx, other in enumerate(problem.events):
            if other.teacher_id != event.teacher_id:
                continue
            start, _room = solution.placements[other_idx]
            loads[start // periods] += other.duration
        mean = sum(loads[d] for d in active) / len(active)
        if teacher_raw.get(event.teacher_id, {}).get("S6", 0.0) > 0:
            notes.append(
                PenaltyNote(
                    "S6",
                    "context",
                    None,
                    f"Teacher {event.teacher_id} has {loads[day]} slots on {day_name} versus a mean of {mean:.2f} on active days.",
                )
            )

    # S10: this event sits in a section/day where a student demand is violated.
    for demand in problem.dataset.student_demands:
        if demand.section_id not in event.section_ids:
            continue
        day_periods = [set() for _ in range(len(problem.config.days))]
        for other_idx, other in enumerate(problem.events):
            if demand.section_id not in other.section_ids:
                continue
            start, _room = solution.placements[other_idx]
            for slot in _slots(problem, start, other.duration):
                day_periods[slot // periods].add(slot % periods)
        if demand.rule_type == "no_first_slot":
            violated = any(0 in occupied for occupied in day_periods)
        elif demand.rule_type == "no_last_slot":
            violated = any((periods - 1) in occupied for occupied in day_periods)
        elif demand.target_day is not None:
            target = problem.config.days.index(demand.target_day)
            violated = bool(day_periods[target])
        else:
            violated = all(bool(occupied) for occupied in day_periods)
        if violated:
            notes.append(
                PenaltyNote(
                    "S10",
                    "context",
                    None,
                    f"Student demand {demand.demand_id} for section {demand.section_id} ({demand.rule_type}) is violated on this timetable.",
                )
            )

    return notes


def explain_event(problem: "Problem", solution: "Solution", event_idx: int) -> list[PenaltyNote]:
    """Return hard, exact and context notes for one event."""

    if not 0 <= event_idx < len(problem.events):
        raise IndexError(event_idx)
    return [
        *_hard_notes(problem, solution, event_idx),
        *_exact_notes(problem, solution, event_idx),
        *_context_notes(problem, solution, event_idx),
    ]


__all__ = ["PenaltyNote", "explain_event"]
