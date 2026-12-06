"""Move evaluation contract; exact full recomputation is the reference oracle."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

from timetabler.model.solution import (
    IllegalMoveError,
    Move,
    Solution,
    _resulting_placements,
    apply_move,
    build_cache,
    is_legal_move,
)

from .evaluator import CostBreakdown, evaluate
from .soft import S3_AVOID_COST, S3_AVAILABLE_COST, _long_run_penalty


@dataclass(frozen=True)
class DeltaResult:
    """Cheap scalar view of an evaluated candidate move."""

    legal: bool
    d_total: float
    d_hv: int
    new_total: float
    new_hv: int


def delta(problem, solution: Solution, move: Move) -> CostBreakdown:
    """Return the full affected-entity after-move breakdown without mutation."""

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    if problem.hard_rules:
        return _delta_reference(problem, solution, move)
    _, candidate = _incremental_breakdown(problem, solution, move)
    return candidate


def _delta_reference(problem, solution: Solution, move: Move) -> CostBreakdown:
    """Full-recompute oracle retained for tests and diagnostic breakdowns."""

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    return evaluate(problem, apply_move(problem, solution, move))


def delta_total(problem, solution: Solution, move: Move) -> DeltaResult:
    """Return an affected-entity incremental scalar evaluation of a legal move.

    Raw soft contributions are recomputed only for moved events and their
    teachers, sections, offerings, and section demands. Occupancy tables are
    copied then adjusted for the moved event(s). Arbitrary H10 hooks use the
    full-recompute oracle because their dependencies are user-defined.
    """

    if not is_legal_move(problem, solution, move):
        current = _baseline_cost(problem, solution)
        return DeltaResult(False, 0.0, 0, current.total, current.hard_violations)
    if problem.hard_rules:
        current = _baseline_cost(problem, solution)
        candidate = evaluate(problem, apply_move(problem, solution, move))
        return DeltaResult(True, candidate.total - current.total, candidate.hard_violations - current.hard_violations, candidate.total, candidate.hard_violations)

    current, candidate = _incremental_breakdown(problem, solution, move)
    return DeltaResult(
        True,
        candidate.total - current.total,
        candidate.hard_violations - current.hard_violations,
        candidate.total,
        candidate.hard_violations,
    )


def _incremental_breakdown(problem, solution, move):
    """Recompute only cost contributions owned by affected entities."""

    original_cache = solution._cache
    current = _baseline_cost(problem, solution)
    # _baseline_cost may have populated a lazy cache. Preserve the input cache
    # exactly, as required by the delta API.
    solution._cache = original_cache
    old_cache = (
        original_cache
        if _cache_matches(problem, solution, original_cache)
        else build_cache(problem, solution)
    )
    placements_after = _resulting_placements(problem, solution, move)
    changed = [problem.event_index[move.event_id]]
    if move.other_event_id is not None:
        changed.append(problem.event_index[move.other_event_id])
    changed = sorted(set(changed))

    teacher_occ = old_cache.teacher_occ.copy()
    section_occ = old_cache.section_occ.copy()
    room_occ = old_cache.room_occ.copy()
    occupancy = (teacher_occ, section_occ, room_occ)
    touched_teacher_cells: set[tuple[int, int]] = set()
    touched_section_cells: set[tuple[int, int]] = set()
    touched_room_cells: set[tuple[int, int]] = set()
    for idx in changed:
        event = problem.events[idx]
        for placement in (solution.placements[idx], placements_after[idx]):
            start, room_idx = placement
            if not 0 <= room_idx < len(problem.room_ids):
                continue
            for slot in range(max(0, start), min(problem.config.total_slots, start + event.duration)):
                touched_teacher_cells.add((problem.teacher_index[event.teacher_id], slot))
                touched_room_cells.add((room_idx, slot))
                touched_section_cells.update((problem.section_index[sid], slot) for sid in event.section_ids)
        _adjust_event_occupancy(problem, occupancy, idx, solution.placements[idx], -1)
        _adjust_event_occupancy(problem, occupancy, idx, placements_after[idx], 1)

    hard_by_type = dict(current.hard_by_type)
    teacher_incident_deltas: dict[str, int] = {}
    section_incident_deltas: dict[str, int] = {}
    for row_idx, slot in touched_teacher_cells:
        difference = comb(int(teacher_occ[row_idx, slot]), 2) - comb(int(old_cache.teacher_occ[row_idx, slot]), 2)
        hard_by_type["H1"] += difference
        teacher_id = problem.teacher_ids[row_idx]
        teacher_incident_deltas[teacher_id] = teacher_incident_deltas.get(teacher_id, 0) + difference
    for row_idx, slot in touched_room_cells:
        hard_by_type["H2"] += comb(int(room_occ[row_idx, slot]), 2) - comb(int(old_cache.room_occ[row_idx, slot]), 2)
    for row_idx, slot in touched_section_cells:
        difference = comb(int(section_occ[row_idx, slot]), 2) - comb(int(old_cache.section_occ[row_idx, slot]), 2)
        hard_by_type["H4"] += difference
        section_id = problem.section_ids[row_idx]
        section_incident_deltas[section_id] = section_incident_deltas.get(section_id, 0) + difference
    hard_by_type["H10"] = 0
    new_hv = sum(hard_by_type.values())
    raw = dict(current.soft_raw)
    affected_teachers = {problem.events[idx].teacher_id for idx in changed}
    affected_sections = {sid for idx in changed for sid in problem.events[idx].section_ids}
    affected_offerings = {problem.events[idx].offering_id for idx in changed}
    teacher_raw_deltas: dict[str, dict[str, float]] = {}
    section_raw_deltas: dict[str, dict[str, float]] = {}

    def add_delta(table, entity, term, difference):
        entity_terms = table.setdefault(entity, {})
        entity_terms[term] = entity_terms.get(term, 0.0) + difference

    affected_section_days: set[tuple[str, int]] = set()
    affected_teacher_days: set[tuple[str, int]] = set()
    for idx in changed:
        event = problem.events[idx]
        for start in (solution.placements[idx][0], placements_after[idx][0]):
            day = start // problem.config.slots_per_day
            affected_section_days.update((sid, day) for sid in event.section_ids)
            affected_teacher_days.add((event.teacher_id, day))

    # S1 and S2 are local to section/teacher-day rows in occupancy.
    for section_id, day in affected_section_days:
        old_row = old_cache.section_occ[problem.section_index[section_id]]
        before = _row_day_idle(problem, old_row, day)
        after = _row_day_idle(problem, section_occ[problem.section_index[section_id]], day)
        s1_delta = after - before
        s2_delta = _row_day_run(problem, section_occ[problem.section_index[section_id]], day) - _row_day_run(problem, old_row, day)
        raw["S1"] += s1_delta
        raw["S2"] += s2_delta
        add_delta(section_raw_deltas, section_id, "S1", s1_delta)
        add_delta(section_raw_deltas, section_id, "S2", s2_delta)
    for teacher_id, day in affected_teacher_days:
        old_row = old_cache.teacher_occ[problem.teacher_index[teacher_id]]
        new_row = teacher_occ[problem.teacher_index[teacher_id]]
        s2_delta = _row_day_run(problem, new_row, day) - _row_day_run(problem, old_row, day)
        raw["S2"] += s2_delta
        add_delta(teacher_raw_deltas, teacher_id, "S2", s2_delta)

    # Event-local terms (S3, S7-S9, S11).
    for idx in changed:
        event = problem.events[idx]
        raw_old = _event_terms(problem, event, solution.placements[idx])
        raw_new = _event_terms(problem, event, placements_after[idx])
        for term in ("S3", "S7", "S8", "S9", "S11"):
            difference = raw_new[term] - raw_old[term]
            raw[term] += difference
            if term == "S3":
                add_delta(teacher_raw_deltas, event.teacher_id, term, difference)

    # S4 is offering-local; S5 and S10 are section-local; S6 is teacher-local.
    for offering_id in affected_offerings:
        raw["S4"] += _offering_repeat_penalty(problem, placements_after, offering_id) - _offering_repeat_penalty(problem, solution.placements, offering_id)
    for section_id in affected_sections:
        s5_delta = _section_room_penalty(problem, placements_after, section_id) - _section_room_penalty(problem, solution.placements, section_id)
        s10_delta = _section_demand_penalty(problem, section_occ, section_id) - _section_demand_penalty(problem, old_cache.section_occ, section_id)
        raw["S5"] += s5_delta
        raw["S10"] += s10_delta
        add_delta(section_raw_deltas, section_id, "S5", s5_delta)
        add_delta(section_raw_deltas, section_id, "S10", s10_delta)
    for teacher_id in affected_teachers:
        s6_delta = _teacher_balance_penalty(problem, teacher_occ, teacher_id) - _teacher_balance_penalty(problem, old_cache.teacher_occ, teacher_id)
        raw["S6"] += s6_delta
        add_delta(teacher_raw_deltas, teacher_id, "S6", s6_delta)

    normalized = {
        term: min(1.0, max(0.0, value / problem.soft_norms[term])) if problem.soft_norms.get(term, 0.0) > 0 else 0.0
        for term, value in raw.items()
    }
    new_total = problem.config.hard_weight * new_hv + sum(
        normalized[term] * problem.config.weights.get(term, 0.0) for term in normalized
    )
    per_teacher = dict(current.per_teacher)
    for teacher_id in affected_teachers:
        per_teacher[teacher_id] += problem.config.hard_weight * teacher_incident_deltas.get(teacher_id, 0)
        for term, difference in teacher_raw_deltas.get(teacher_id, {}).items():
            norm = problem.soft_norms.get(term, 0.0)
            if norm > 0:
                per_teacher[teacher_id] += difference / norm * problem.config.weights.get(term, 0.0)
    per_section = dict(current.per_section)
    for section_id in affected_sections:
        per_section[section_id] += problem.config.hard_weight * section_incident_deltas.get(section_id, 0)
        for term, difference in section_raw_deltas.get(section_id, {}).items():
            norm = problem.soft_norms.get(term, 0.0)
            if norm > 0:
                per_section[section_id] += difference / norm * problem.config.weights.get(term, 0.0)
    candidate = CostBreakdown(
        hard_violations=new_hv,
        hard_penalty=problem.config.hard_weight * new_hv,
        soft_raw=raw,
        soft_normalized=normalized,
        soft_weighted={term: normalized[term] * problem.config.weights.get(term, 0.0) for term in normalized},
        total=new_total,
        per_teacher=per_teacher,
        per_section=per_section,
        hard_by_type=hard_by_type,
    )
    return current, candidate


def _cache_matches(problem, solution, cache) -> bool:
    return (
        cache is not None
        and cache.signature == tuple(solution.placements)
        and cache.problem_key == (id(problem), problem.config.hard_weight, tuple(sorted(problem.config.weights.items())))
    )


def _baseline_cost(problem, solution) -> CostBreakdown:
    previous = solution._cache
    if _cache_matches(problem, solution, previous) and isinstance(previous.breakdown, CostBreakdown):
        return previous.breakdown
    try:
        return evaluate(problem, solution)
    finally:
        solution._cache = previous


def _adjust_event_occupancy(problem, tables, event_idx, placement, amount):
    teacher_occ, section_occ, room_occ = tables
    event = problem.events[event_idx]
    start, room_idx = placement
    if not 0 <= room_idx < len(problem.room_ids):
        return
    for slot in range(max(0, start), min(problem.config.total_slots, start + event.duration)):
        teacher_occ[problem.teacher_index[event.teacher_id], slot] += amount
        room_occ[room_idx, slot] += amount
        for section_id in event.section_ids:
            section_occ[problem.section_index[section_id], slot] += amount


def _row_day_periods(problem, row, day):
    start = day * problem.config.slots_per_day
    end = start + problem.config.slots_per_day
    return {period for period, count in enumerate(row[start:end]) if count > 0}


def _row_day_idle(problem, row, day):
    periods = _row_day_periods(problem, row, day)
    return max(0, max(periods) - min(periods) + 1 - len(periods)) if len(periods) > 1 else 0


def _row_day_run(problem, row, day):
    return _long_run_penalty(_row_day_periods(problem, row, day))


def _event_terms(problem, event, placement):
    start, room_idx = placement
    periods = problem.config.slots_per_day
    slots = tuple(slot for slot in range(start, start + event.duration) if 0 <= slot < problem.config.total_slots)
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


def _offering_repeat_penalty(problem, placements, offering_id):
    events = [event for event in problem.events if event.offering_id == offering_id]
    days = {placements[problem.event_index[event.event_id]][0] // problem.config.slots_per_day for event in events}
    return max(0, len(events) - len(days))


def _section_room_penalty(problem, placements, section_id):
    entries = []
    room_ids = set()
    for idx, event in enumerate(problem.events):
        if section_id not in event.section_ids:
            continue
        start, room_idx = placements[idx]
        room_ids.add(room_idx)
        room = problem.dataset.rooms[problem.room_ids[room_idx]]
        entries.append((start, start + event.duration, room.building))
    penalty = max(0, len(room_ids) - 1)
    periods = problem.config.slots_per_day
    for left in entries:
        for right in entries:
            if left[0] < right[0] and left[1] == right[0] and left[0] // periods == right[0] // periods and left[2] != right[2]:
                penalty += 1
    return penalty


def _teacher_balance_penalty(problem, occupancy, teacher_id):
    row = occupancy[problem.teacher_index[teacher_id]]
    active_days = problem.teacher_active_day_indices[problem.teacher_index[teacher_id]]
    if len(active_days) <= 1:
        return 0.0
    per_day = problem.config.slots_per_day
    loads = [sum(int(value) for value in row[day * per_day : (day + 1) * per_day]) for day in active_days]
    mean = sum(loads) / len(active_days)
    return sum(abs(load - mean) for load in loads)


def _section_demand_penalty(problem, occupancy, section_id):
    row = occupancy[problem.section_index[section_id]]
    periods = problem.config.slots_per_day
    days = len(problem.config.days)
    occupied_by_day = [
        {p for p, count in enumerate(row[day * periods : (day + 1) * periods]) if count > 0}
        for day in range(days)
    ]
    penalty = 0.0
    for demand in problem.dataset.student_demands:
        if demand.section_id != section_id:
            continue
        if demand.rule_type == "no_first_slot":
            count = sum(0 in occupied for occupied in occupied_by_day)
        elif demand.rule_type == "no_last_slot":
            count = sum(periods - 1 in occupied for occupied in occupied_by_day)
        elif demand.target_day is not None:
            count = int(bool(occupied_by_day[problem.config.days.index(demand.target_day)]))
        else:
            count = int(all(bool(occupied) for occupied in occupied_by_day))
        penalty += demand.weight * count
    return penalty
