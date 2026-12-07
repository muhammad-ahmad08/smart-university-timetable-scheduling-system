"""Raw, non-negative implementations of soft constraints S1 through S11."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from timetabler.model.problem import Problem
    from timetabler.model.solution import Placement, Solution

S3_AVOID_COST = 1.0
S3_AVAILABLE_COST = 0.25

# Terms that depend on exactly one event and its placement.  Splitting them out
# lets constructive search and repair score a placement without a full
# recompute while still sharing one implementation with ``evaluate``.
SEPARABLE_TERMS = ("S3", "S7", "S8", "S9", "S11")


def evaluate_soft(problem: Problem, solution: Solution):
    """Compute raw penalties and per-entity raw attribution in one pass."""

    config = problem.config
    days = len(config.days)
    periods = config.slots_per_day
    total = config.total_slots
    raw = {f"S{i}": 0.0 for i in range(1, 12)}
    teacher_parts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    section_parts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    section_periods: dict[tuple[str, int], set[int]] = defaultdict(set)
    teacher_periods: dict[tuple[str, int], set[int]] = defaultdict(set)
    section_event_data: dict[str, list[tuple[int, int, int, str, str]]] = defaultdict(list)
    offering_days: dict[str, set[int]] = defaultdict(set)
    teacher_daily_load: dict[str, list[int]] = {tid: [0] * days for tid in problem.teacher_ids}
    for event_idx, (event, (start, room_idx)) in enumerate(zip(problem.events, solution.placements)):
        occupied = tuple(slot for slot in range(start, start + event.duration) if 0 <= slot < total)
        if not occupied:
            continue
        day = start // periods
        room = problem.dataset.rooms[problem.room_ids[room_idx]] if 0 <= room_idx < len(problem.room_ids) else None
        for slot in occupied:
            day_idx, period = divmod(slot, periods)
            teacher_periods[(event.teacher_id, day_idx)].add(period)
            teacher_daily_load[event.teacher_id][day_idx] += 1
            for section_id in event.section_ids:
                section_periods[(section_id, day_idx)].add(period)
                section_event_data[section_id].append(
                    (slot, slot + 1, room_idx, room.building if room else "", event.event_id)
                )
            status = problem.dataset.status_for(event.teacher_id, slot)
            cell_cost = S3_AVOID_COST if status == "avoid" else (
                S3_AVAILABLE_COST
                if status == "available" and problem.teacher_has_preferences[problem.event_teacher[event_idx]]
                else 0.0
            )
            raw["S3"] += cell_cost
            teacher_parts[event.teacher_id]["S3"] += cell_cost
        offering_days[event.offering_id].add(day)

        # Event-based terms are counted once even for shared-section offerings.
        if event.course_type == "lecture" and (start % periods) + event.duration == periods:
            raw["S7"] += 1
        if set(occupied).intersection(config.friday_break_slots):
            raw["S8"] += 1
        if set(occupied).intersection(config.reserved_blocks):
            raw["S9"] += 1
        if room is not None and room.capacity:
            raw["S11"] += max(0.0, (room.capacity - event.audience_size) / room.capacity)

    # S1: idle periods inside each section/day span.
    for section_id in problem.section_ids:
        for day in range(days):
            occupied = section_periods[(section_id, day)]
            penalty = max(0, max(occupied) - min(occupied) + 1 - len(occupied)) if len(occupied) > 1 else 0
            raw["S1"] += penalty
            section_parts[section_id]["S1"] += penalty

    # S2: maximal occupied runs longer than three, separately for each resource.
    for (teacher_id, day), occupied in teacher_periods.items():
        run_penalty = _long_run_penalty(occupied)
        raw["S2"] += run_penalty
        teacher_parts[teacher_id]["S2"] += run_penalty
    for (section_id, day), occupied in section_periods.items():
        run_penalty = _long_run_penalty(occupied)
        raw["S2"] += run_penalty
        section_parts[section_id]["S2"] += run_penalty

    # S4: repeated sessions that share a day.
    by_offering: dict[str, int] = defaultdict(int)
    for event in problem.events:
        by_offering[event.offering_id] += 1
    for offering_id, count in by_offering.items():
        penalty = max(0, count - len(offering_days.get(offering_id, set())))
        raw["S4"] += penalty

    # S5: distinct rooms and back-to-back room/building changes per section.
    for section_id in problem.section_ids:
        entries = section_event_data[section_id]
        distinct_rooms = {entry[2] for entry in entries}
        # Use event-level ranges rather than duration cells to avoid duplicate room counts.
        events_for_section = [
            (problem.events[i], solution.placements[i])
            for i in range(min(len(problem.events), len(solution.placements)))
            if section_id in problem.events[i].section_ids
        ]
        penalty = max(0, len(distinct_rooms) - 1)
        event_ranges = []
        for event, (start, room_idx) in events_for_section:
            room = problem.dataset.rooms[problem.room_ids[room_idx]] if 0 <= room_idx < len(problem.room_ids) else None
            event_ranges.append((start, start + event.duration, room.building if room else ""))
        for left in event_ranges:
            for right in event_ranges:
                if left[0] < right[0] and left[1] == right[0] and left[0] // periods == right[0] // periods and left[2] != right[2]:
                    penalty += 1
        raw["S5"] += penalty
        section_parts[section_id]["S5"] += penalty

    # S6: teacher load deviations across data-defined active days.
    for idx, teacher_id in enumerate(problem.teacher_ids):
        active_days = problem.teacher_active_day_indices[idx]
        if len(active_days) <= 1:
            continue
        total_load = sum(teacher_daily_load[teacher_id])
        mean = total_load / len(active_days)
        penalty = sum(abs(teacher_daily_load[teacher_id][day] - mean) for day in active_days)
        raw["S6"] += penalty
        teacher_parts[teacher_id]["S6"] += penalty

    # S10: weighted weekly demand violations, with a demand counted per its rule.
    for demand in problem.dataset.student_demands:
        periods_by_day = [section_periods[(demand.section_id, day)] for day in range(days)]
        if demand.rule_type == "no_first_slot":
            count = sum(0 in occupied for occupied in periods_by_day)
        elif demand.rule_type == "no_last_slot":
            count = sum((periods - 1) in occupied for occupied in periods_by_day)
        elif demand.target_day is not None:
            target = config.days.index(demand.target_day)
            count = int(bool(periods_by_day[target]))
        else:
            count = int(all(bool(occupied) for occupied in periods_by_day))
        weighted = demand.weight * count
        raw["S10"] += weighted
        section_parts[demand.section_id]["S10"] += weighted

    return raw, teacher_parts, section_parts


def separable_soft_raw(problem: Problem, event_idx: int, placement: Placement) -> dict[str, float]:
    """Raw S3, S7, S8, S9 and S11 contribution of one event at one placement.

    These five terms do not depend on any other event, which is what lets the
    constructive heuristic and repair score a placement in isolation.  Keeping
    this function as the single implementation (``evaluate_soft`` and the delta
    evaluator both follow the same rules) prevents silent drift between the
    reference objective and the fast solver paths.
    """

    event = problem.events[event_idx]
    start, room_idx = placement
    periods = problem.config.slots_per_day
    total_slots = problem.config.total_slots
    slots = tuple(slot for slot in range(start, start + event.duration) if 0 <= slot < total_slots)
    teacher_idx = problem.teacher_index[event.teacher_id]
    declared_preference = problem.teacher_has_preferences[teacher_idx]
    s3 = 0.0
    for slot in slots:
        status = problem.dataset.status_for(event.teacher_id, slot)
        s3 += S3_AVOID_COST if status == "avoid" else (
            S3_AVAILABLE_COST if status == "available" and declared_preference else 0.0
        )
    room = problem.dataset.rooms[problem.room_ids[room_idx]]
    return {
        "S3": s3,
        "S7": float(event.course_type == "lecture" and start % periods + event.duration == periods),
        "S8": float(bool(set(slots).intersection(problem.config.friday_break_slots))),
        "S9": float(bool(set(slots).intersection(problem.config.reserved_blocks))),
        "S11": max(0.0, (room.capacity - event.audience_size) / room.capacity),
    }


def _long_run_penalty(occupied: set[int]) -> int:
    """Count excess periods for maximal runs in a single day's period set."""

    if not occupied:
        return 0
    ordered = sorted(occupied)
    penalty = 0
    run = 1
    for previous, current in zip(ordered, ordered[1:]):
        if current == previous + 1:
            run += 1
        else:
            penalty += max(0, run - 3)
            run = 1
    return penalty + max(0, run - 3)
