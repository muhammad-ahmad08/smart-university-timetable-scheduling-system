"""Progressively wider repair levels (Spec 5)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

from timetabler.constraints import (
    clash_count_for,
    conflict_events,
    current_cost,
    delta_total,
    evaluate,
)
from timetabler.model import (
    Move,
    Placement,
    Problem,
    Solution,
    apply_move_inplace,
    build_cache,
    undo_move,
)
from timetabler.solvers import (
    SA_DEFAULT_PARAMS,
    build_context,
    solve_sa_from,
)

from .perturbation import RepairPenalty, event_delta, unlock_neighbourhood


@dataclass
class LevelOutcome:
    """Instrumentation returned by one repair level."""

    changed: dict[str, tuple[int, str]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    delta_evaluations: int = 0
    full_evaluations: int = 0


def level1_reinsert(
    problem: Problem,
    solution: Solution,
    affected: Sequence[int],
    baseline_placements: Sequence[Placement],
    penalty: RepairPenalty,
    *,
    passes: int = 2,
) -> LevelOutcome:
    """Exhaustively reinsert each directly hit event with everything else fixed.

    A domain holds roughly 100-200 placements and one delta is cheap, so the
    exhaustive scan is both faster and more reliable than a heuristic for the
    common case.  The lambda-weighted key makes room-only and same-day moves win
    whenever their soft cost is comparable, subsuming the PRD's "cheap
    alternative first" idea.
    """

    started = perf_counter()
    order = sorted(
        (int(index) for index in affected),
        key=lambda index: (
            len(problem.domains[problem.events[index].event_id]),
            problem.events[index].event_id,
        ),
    )
    changed: dict[str, tuple[int, str]] = {}
    delta_evaluations = 0
    candidates = 0
    moves_applied = 0
    passes_run = 0

    for _ in range(max(0, int(passes))):
        passes_run += 1
        _, hv = current_cost(problem, solution)
        if hv == 0:
            break
        for index in order:
            event = problem.events[index]
            current = tuple(solution.placements[index])
            best_placement = current
            best_key: tuple[float, int, int, int] | None = None
            for placement in problem.domains[event.event_id]:
                move = Move("relocate", event.event_id, placement[0], placement[1])
                result = delta_total(problem, solution, move)
                delta_evaluations += 1
                candidates += 1
                penalty_delta = penalty.delta(problem, solution, move)
                visible = event_delta(problem, index, baseline_placements[index], placement)
                key = (
                    float(result.d_total) + penalty_delta,
                    visible,
                    int(placement[0]),
                    int(placement[1]),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_placement = tuple(placement)
            if best_placement == current:
                continue
            move = Move("relocate", event.event_id, best_placement[0], best_placement[1])
            apply_move_inplace(problem, solution, move)
            penalty.apply(problem, solution, move)
            changed[event.event_id] = (1, "directly_hit")
            moves_applied += 1

    return LevelOutcome(
        changed=changed,
        delta_evaluations=delta_evaluations,
        stats={
            "seconds": perf_counter() - started,
            "passes": passes_run,
            "candidates": candidates,
            "moves_applied": moves_applied,
        },
    )


def _blockers_at(
    problem: Problem,
    solution: Solution,
    event_idx: int,
    placement: Placement,
    tabu: set[int],
) -> list[int]:
    """Return events that would clash with ``event_idx`` at ``placement``."""

    event = problem.events[event_idx]
    start, room_idx = placement
    blockers: list[int] = []
    for other_idx, other in enumerate(problem.events):
        if other_idx == event_idx or other_idx in tabu:
            continue
        other_start, other_room = solution.placements[other_idx]
        overlap = range(
            max(start, other_start),
            min(start + event.duration, other_start + other.duration),
        )
        if not overlap:
            continue
        if (
            event.teacher_id == other.teacher_id
            or room_idx == other_room
            or set(event.section_ids).intersection(other.section_ids)
        ):
            blockers.append(other_idx)
    return sorted(blockers)


def _rank_candidates(
    problem: Problem,
    solution: Solution,
    event_idx: int,
    baseline_placements: Sequence[Placement],
    penalty: RepairPenalty,
    context,
    limit: int,
) -> list[Placement]:
    event = problem.events[event_idx]
    current = tuple(solution.placements[event_idx])
    domain = problem.domains[event.event_id]
    scored: list[tuple[int, float, int, int, Placement]] = []
    for candidate_index, placement in enumerate(domain):
        if tuple(placement) == current:
            continue
        clashes = clash_count_for(problem, solution, event_idx, placement)
        visible = event_delta(problem, event_idx, baseline_placements[event_idx], placement)
        weighted = penalty.lam * visible + float(context.dom_static[event_idx][candidate_index])
        scored.append(
            (clashes, weighted, int(placement[0]), int(placement[1]), tuple(placement))
        )
    scored.sort()
    return [item[-1] for item in scored[: max(0, int(limit))]]


def _zero_clash_placement(
    problem: Problem,
    solution: Solution,
    event_idx: int,
    baseline_placements: Sequence[Placement],
    penalty: RepairPenalty,
    context,
) -> Placement | None:
    event = problem.events[event_idx]
    current = tuple(solution.placements[event_idx])
    best: tuple[float, int, int, Placement] | None = None
    for candidate_index, placement in enumerate(problem.domains[event.event_id]):
        if tuple(placement) == current:
            continue
        if clash_count_for(problem, solution, event_idx, placement) != 0:
            continue
        visible = event_delta(problem, event_idx, baseline_placements[event_idx], placement)
        key = (
            penalty.lam * visible + float(context.dom_static[event_idx][candidate_index]),
            int(placement[0]),
            int(placement[1]),
            tuple(placement),
        )
        if best is None or key < best:
            best = key
    return None if best is None else best[-1]


def _assert_clean_rollback(problem: Problem, solution: Solution, placements: Sequence[Placement]) -> None:
    """A failed ejection must leave no placement or cache residue."""

    if list(solution.placements) != list(placements):
        raise AssertionError("failed ejection changed placements")
    if solution._cache is None:
        raise AssertionError("failed ejection cleared the cache")
    fresh = build_cache(problem, solution)
    cache = solution._cache
    if not (
        (cache.teacher_occ == fresh.teacher_occ).all()
        and (cache.section_occ == fresh.section_occ).all()
        and (cache.room_occ == fresh.room_occ).all()
        and cache.signature == fresh.signature
    ):
        raise AssertionError("failed ejection left a stale cache")


def level2_eject(
    problem: Problem,
    solution: Solution,
    affected: Sequence[int],
    baseline_placements: Sequence[Placement],
    penalty: RepairPenalty,
    *,
    depth: int = 2,
    candidates: int = 10,
    max_blockers: int = 2,
    time_cap_s: float = 2.0,
    start_time: float | None = None,
) -> LevelOutcome:
    """Eject at most ``depth`` blocker layers, rolling back every failed attempt.

    A blocker can often be moved instead of re-optimising the whole
    neighbourhood, but a failed chain must be invisible: each attempt snapshots
    placements, the occupancy cache and the perturbation state, and restores all
    three exactly when it cannot finish.
    """

    started = perf_counter()
    deadline = (start_time if start_time is not None else started) + max(0.0, time_cap_s)
    initial_full = 0
    if solution._cache is None:
        # delta_total needs a complete cached breakdown, not just occupancy.
        evaluate(problem, solution)
        initial_full = 1
    context = build_context(problem)
    affected_set = set(int(index) for index in affected)
    changed: dict[str, tuple[int, str]] = {}
    stats: dict[str, Any] = {
        "seconds": 0.0,
        "attempts": 0,
        "successes": 0,
        "candidates_tried": 0,
        "rollbacks": 0,
        "timed_out": False,
    }

    def timed_out() -> bool:
        if perf_counter() >= deadline:
            stats["timed_out"] = True
            return True
        return False

    undo_tokens: list[Any] = []

    def snapshot():
        return (
            len(undo_tokens),
            penalty.snapshot(),
            dict(changed),
            list(solution.placements),
        )

    def restore(snap) -> None:
        depth, penalty_state, changed_state, expected = snap
        # The undo tokens are the primary rollback mechanism; the penalty and
        # change annotations are restored alongside them because they are not
        # part of Solution's cached state.
        while len(undo_tokens) > depth:
            undo_move(problem, solution, undo_tokens.pop())
        penalty.restore(penalty_state)
        changed.clear()
        changed.update(changed_state)
        _assert_clean_rollback(problem, solution, expected)

    def commit(event_idx: int, placement: Placement) -> None:
        event = problem.events[event_idx]
        move = Move("relocate", event.event_id, placement[0], placement[1])
        undo_tokens.append(apply_move_inplace(problem, solution, move))
        penalty.apply(problem, solution, move)
        changed[event.event_id] = (2, "ejected_blocker")

    def eject(event_idx: int, current_depth: int, tabu: set[int]) -> bool:
        if timed_out():
            return False
        ranked = _rank_candidates(
            problem,
            solution,
            event_idx,
            baseline_placements,
            penalty,
            context,
            int(candidates),
        )
        for placement in ranked:
            stats["candidates_tried"] += 1
            blockers = _blockers_at(problem, solution, event_idx, placement, tabu)
            if not blockers:
                commit(event_idx, placement)
                return True
            if current_depth == 0 or len(blockers) > int(max_blockers):
                continue

            snap = snapshot()
            commit(event_idx, placement)
            relocated = True
            for blocker in blockers:
                target = _zero_clash_placement(
                    problem,
                    solution,
                    blocker,
                    baseline_placements,
                    penalty,
                    context,
                )
                if target is not None:
                    commit(blocker, target)
                    continue
                if current_depth > 1 and eject(
                    blocker, current_depth - 1, tabu | {event_idx}
                ):
                    continue
                relocated = False
                break
            if relocated:
                return True
            restore(snap)
            stats["rollbacks"] += 1
        return False

    conflict = conflict_events(problem, solution)
    order = sorted(
        conflict,
        key=lambda index: (
            0 if index in affected_set else 1,
            problem.events[index].event_id,
        ),
    )
    for index in order:
        if timed_out():
            break
        if index not in set(conflict_events(problem, solution)):
            continue
        snap = snapshot()
        stats["attempts"] += 1
        if eject(index, int(depth), set()):
            stats["successes"] += 1
            conflict = conflict_events(problem, solution)
        else:
            restore(snap)
            stats["rollbacks"] += 1

    stats["seconds"] = perf_counter() - started
    return LevelOutcome(
        changed=changed,
        stats=stats,
        full_evaluations=initial_full,
    )


def level3_search(
    problem: Problem,
    solution: Solution,
    affected: Sequence[int],
    baseline_placements: Sequence[Placement],
    penalty: RepairPenalty,
    *,
    params: dict[str, Any] | None = None,
    seed: int = 0,
) -> LevelOutcome:
    """Search the perturbation neighbourhood with the shared SA driver.

    SA is warm-started from the current repair state and restricted to ``A`` plus
    ranked unlocking neighbours.  The shared best tracking keeps the returned
    state no worse than the warm start under the lambda-weighted repair objective.
    """

    started = perf_counter()
    settings = {} if params is None else dict(params)
    sa_params = deepcopy(SA_DEFAULT_PARAMS)
    user_sa_params = settings.get("level3_sa_params") or {}
    if not isinstance(user_sa_params, dict):
        raise ValueError("level3_sa_params must be a dictionary")
    sa_params.update(deepcopy(user_sa_params))
    sa_params["max_evaluations"] = int(settings.get("level3_max_evaluations", 2500))
    sa_params["time_budget_s"] = float(settings.get("level3_time_cap_s", 2.0))

    baseline_solution = Solution(list(baseline_placements))
    affected_set = set(int(index) for index in affected)
    unlocked = unlock_neighbourhood(
        problem,
        baseline_solution,
        affected_set,
        days=int(settings.get("neighbourhood_days", 1)),
        cap=int(settings.get("neighbourhood_cap", 80)),
    )
    movable = sorted(affected_set.union(unlocked))
    before = list(solution.placements)
    result = solve_sa_from(
        problem,
        sa_params,
        int(seed),
        initial_solution=solution,
        movable_events=movable,
        penalty=penalty,
    )
    after = list(result.best_solution.placements)
    changed: dict[str, tuple[int, str]] = {}
    outside_moved = 0
    for index, placement in enumerate(after):
        if tuple(placement) == tuple(before[index]):
            continue
        event_id = problem.events[index].event_id
        if index in affected_set:
            changed[event_id] = (3, "directly_hit")
        else:
            changed[event_id] = (3, "neighbourhood_reopt")
            outside_moved += 1
    solution.placements = after
    solution._cache = (
        result.best_solution._cache.clone()
        if result.best_solution._cache is not None
        else None
    )
    return LevelOutcome(
        changed=changed,
        stats={
            "seconds": perf_counter() - started,
            "movable": len(movable),
            "unlocked": len(unlocked),
            "outside_moved": outside_moved,
            "stop_reason": result.stop_reason,
            "sa_evaluations": int(result.evaluations),
            "sa_full_evaluations": int(result.full_evaluations),
            "sa_delta_evaluations": int(result.delta_evaluations),
            "hv_after_search": int(result.best_cost.hard_violations),
            "time_cap_fired": result.stop_reason == "time_budget",
        },
        delta_evaluations=int(result.delta_evaluations),
        full_evaluations=int(result.full_evaluations),
    )


__all__ = ["LevelOutcome", "level1_reinsert", "level2_eject", "level3_search"]
