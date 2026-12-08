"""Neighborhood helpers shared by constructive heuristics and metaheuristics."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from timetabler.model.solution import (
    IllegalMoveError,
    Move,
    MoveKind,
    Placement,
    Solution,
    _resulting_placements,
    build_cache,
    cache_matches,
    is_legal_move,
)


def conflict_indices_from_occupancy(
    problem,
    teacher_occ,
    section_occ,
    room_occ,
    placements,
) -> list[int]:
    """Return events whose resource cells hold more than one occupant.

    This is the single O(events x duration) scan used by both the public
    ``conflict_events`` (cache tables) and the solver layer's
    ``conflict_event_indices`` (``LightOccupancy`` tables), so GA, SA and repair
    cannot drift apart on what "in conflict" means.
    """

    conflicts: list[int] = []
    total_slots = problem.config.total_slots
    room_count = len(problem.room_ids)
    for idx, event in enumerate(problem.events):
        start, room_idx = placements[idx]
        teacher_row = teacher_occ[problem.event_teacher[idx]]
        room_row = room_occ[room_idx] if 0 <= room_idx < room_count else None
        section_rows = [section_occ[section] for section in problem.event_sections[idx]]
        for slot in range(max(0, start), min(start + event.duration, total_slots)):
            if int(teacher_row[slot]) > 1:
                conflicts.append(idx)
                break
            if room_row is not None and int(room_row[slot]) > 1:
                conflicts.append(idx)
                break
            if any(int(row[slot]) > 1 for row in section_rows):
                conflicts.append(idx)
                break
    return conflicts


def conflict_events(problem, solution: Solution) -> list[int]:
    """Return sorted event indices involved in counted hard-constraint clashes.

    Derived from the occupancy cache in O(events x duration): an event is in
    conflict when its teacher, room or any attached section cell has more than
    one occupant.  The former pairwise scan is kept as
    ``_conflict_events_reference`` and cross-checked in tests; the fast version
    is what repair uses on every step, where a quadratic scan per step would be
    prohibitive.
    """

    cache = solution._cache if cache_matches(problem, solution, solution._cache) else build_cache(problem, solution)
    conflicts = set(
        conflict_indices_from_occupancy(
            problem, cache.teacher_occ, cache.section_occ, cache.room_occ, solution.placements
        )
    )
    event_lookup = {event.event_id: i for i, event in enumerate(problem.events)}
    for rule in problem.hard_rules:
        for violation in rule.violations(problem, list(solution.placements)):
            conflicts.update(event_lookup[event_id] for event_id in violation.event_ids if event_id in event_lookup)
    return sorted(conflicts)


def _conflict_events_reference(problem, solution: Solution) -> list[int]:
    """Original O(events^2) conflict scan, retained as a test oracle."""

    cache = build_cache(problem, solution)
    conflicts: set[int] = set()
    for attr, keys in (("teacher_occ", problem.teacher_ids), ("section_occ", problem.section_ids), ("room_occ", problem.room_ids)):
        occupancy = getattr(cache, attr)
        entity_index = {key: idx for idx, key in enumerate(keys)}
        # Pairwise event checks make the returned identities exact, including shared electives.
        for left_idx, right_idx in combinations(range(len(problem.events)), 2):
            left, right = problem.events[left_idx], problem.events[right_idx]
            left_start = solution.placements[left_idx][0]
            right_start = solution.placements[right_idx][0]
            overlap = max(left_start, right_start) < min(left_start + left.duration, right_start + right.duration)
            if not overlap:
                continue
            if attr == "teacher_occ":
                clash = left.teacher_id == right.teacher_id
            elif attr == "room_occ":
                clash = solution.placements[left_idx][1] == solution.placements[right_idx][1]
            else:
                clash = bool(set(left.section_ids).intersection(right.section_ids))
            if clash:
                conflicts.update((left_idx, right_idx))
    for rule in problem.hard_rules:
        event_lookup = {event.event_id: i for i, event in enumerate(problem.events)}
        for violation in rule.violations(problem, list(solution.placements)):
            conflicts.update(event_lookup[event_id] for event_id in violation.event_ids if event_id in event_lookup)
    del cache
    return sorted(conflicts)


def clash_count_for(problem, solution: Solution, event_idx: int, placement: tuple[int, int]) -> int:
    """Count H1/H2/H4 pair incidents an event would cause at a candidate placement."""

    if not 0 <= event_idx < len(problem.events):
        raise IndexError(event_idx)
    event = problem.events[event_idx]
    start, room_idx = placement
    count = 0
    for other_idx, other in enumerate(problem.events):
        if other_idx == event_idx:
            continue
        other_start, other_room = solution.placements[other_idx]
        for slot in range(max(start, other_start), min(start + event.duration, other_start + other.duration)):
            count += int(event.teacher_id == other.teacher_id)
            count += int(room_idx == other_room)
            count += len(set(event.section_ids).intersection(other.section_ids))
    return count


def move_effects(problem, solution: Solution, move: Move) -> list[tuple[int, Placement]]:
    """Return the ``(event_idx, new_placement)`` pairs a legal move would produce.

    Repair needs this so it never re-implements swap/relocate semantics: the
    returned placements are exactly what ``apply_move``/``apply_move_inplace``
    would write.  Illegal moves raise ``IllegalMoveError`` for the same reason
    ``apply_move`` does — silently returning a partial effect would let the
    perturbation tracker drift from the solution.
    """

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    placements = _resulting_placements(problem, solution, move)
    changed = {problem.event_index[move.event_id]}
    if move.other_event_id is not None and move.other_event_id in problem.event_index:
        changed.add(problem.event_index[move.other_event_id])
    return [(index, placements[index]) for index in sorted(changed)]


def sample_legal_move(
    problem,
    solution: Solution,
    rng: Any,
    kind: MoveKind,
    event_idx: int | None = None,
    attempts: int = 20,
    allowed: frozenset[int] | None = None,
) -> Move | None:
    """Sample a legal neighborhood move using only the caller-provided RNG.

    ``allowed`` restricts both the sampled event and any swap partner to a set of
    event indices.  Spec 5 uses it to lock unaffected events during repair
    without a second move implementation; ``allowed=None`` keeps the original
    unrestricted behaviour exactly, including its random draws.
    """

    if not problem.events:
        return None
    if allowed is not None:
        allowed = frozenset(index for index in allowed if 0 <= index < len(problem.events))
        if not allowed:
            return None
        if event_idx is not None and event_idx not in allowed:
            return None
    draw = lambda upper: int(rng.integers(upper)) if hasattr(rng, "integers") else rng.randrange(upper)
    movable_indices = tuple(sorted(allowed)) if allowed is not None else None
    for _ in range(attempts):
        if event_idx is None:
            idx = movable_indices[draw(len(movable_indices))] if movable_indices else draw(len(problem.events))
        else:
            idx = event_idx
        if not 0 <= idx < len(problem.events):
            return None
        event = problem.events[idx]
        start, room_idx = solution.placements[idx]
        move: Move
        if kind == "relocate":
            candidates = problem.domains[event.event_id]
            new_start, new_room = candidates[draw(len(candidates))]
            move = Move(kind, event.event_id, new_start, new_room)
        elif kind == "room":
            candidates = [room for candidate_start, room in problem.domains[event.event_id] if candidate_start == start and room != room_idx]
            if not candidates:
                continue
            move = Move(kind, event.event_id, new_room_idx=candidates[draw(len(candidates))])
        elif kind == "day":
            candidates = [candidate for candidate, _ in problem.domains[event.event_id] if candidate % problem.config.slots_per_day == start % problem.config.slots_per_day and candidate // problem.config.slots_per_day != start // problem.config.slots_per_day]
            if not candidates:
                continue
            move = Move(kind, event.event_id, new_start=candidates[draw(len(candidates))])
        elif kind in {"swap", "lab_swap"}:
            eligible = [
                i for i, other in enumerate(problem.events)
                if i != idx and other.duration == event.duration
                and (allowed is None or i in allowed)
                and (kind != "lab_swap" or (event.duration == 3 and other.duration == 3))
            ]
            if not eligible:
                continue
            other_idx = eligible[draw(len(eligible))]
            move = Move(kind, event.event_id, other_event_id=problem.events[other_idx].event_id)
        else:
            raise ValueError(f"unknown move kind {kind!r}")
        if is_legal_move(problem, solution, move):
            return move
    return None
