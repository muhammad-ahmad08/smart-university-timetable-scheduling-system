"""Progressively wider repair levels (Spec 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

from timetabler.constraints import current_cost, delta_total
from timetabler.model import Move, Placement, Problem, Solution, apply_move_inplace

from .perturbation import RepairPenalty, event_delta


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
    """Ejection-chain placeholder filled in by the Level 2 implementation phase."""

    del problem, solution, affected, baseline_placements, penalty
    del depth, candidates, max_blockers, time_cap_s, start_time
    return LevelOutcome(stats={"seconds": 0.0, "implemented": False})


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
    """Restricted-SA placeholder filled in by the Level 3 implementation phase."""

    del problem, solution, affected, baseline_placements, penalty, params, seed
    return LevelOutcome(stats={"seconds": 0.0, "implemented": False})


__all__ = ["LevelOutcome", "level1_reinsert", "level2_eject", "level3_search"]
