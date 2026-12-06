"""Seeded feasibility-witness search used as a Spec 2 data-pressure check."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

import numpy as np

from timetabler.constraints import clash_count_for, conflict_events, delta_total, evaluate
from timetabler.model import Move, Solution, apply_move, most_constrained_order, verify


@dataclass(frozen=True)
class WitnessResult:
    """Outcome and bounded-search counters for the feasibility witness."""

    solution: Solution | None
    hard_violations: int
    restarts: int
    iterations: int
    elapsed_seconds: float


def _pair_clashes(problem, event_idx: int, placement: tuple[int, int], assigned: list[int], placements):
    """Count clashes with only the already-fixed events during greedy placement."""

    event = problem.events[event_idx]
    start, room_idx = placement
    clashes = 0
    for other_idx in assigned:
        other = problem.events[other_idx]
        other_start, other_room = placements[other_idx]
        overlap_start = max(start, other_start)
        overlap_end = min(start + event.duration, other_start + other.duration)
        for _ in range(overlap_start, overlap_end):
            clashes += int(event.teacher_id == other.teacher_id)
            clashes += int(room_idx == other_room)
            clashes += len(set(event.section_ids).intersection(other.section_ids))
    return clashes


def _greedy(problem, rng) -> Solution:
    """Construct a complete schedule by cheapest-conflict insertion."""

    placements = [problem.domains[event.event_id][0] for event in problem.events]
    assigned: list[int] = []
    for event_idx in most_constrained_order(problem):
        domain = problem.domains[problem.events[event_idx].event_id]
        scores = [(_pair_clashes(problem, event_idx, candidate, assigned, placements), candidate) for candidate in domain]
        best_score = min(score for score, _ in scores)
        choices = [candidate for score, candidate in scores if score == best_score]
        placements[event_idx] = choices[int(rng.integers(len(choices)))]
        assigned.append(event_idx)
    return Solution(placements)


def feasibility_witness(
    problem,
    seed: int = 2026,
    time_limit_seconds: float = 60.0,
    max_restarts: int = 12,
    max_iterations_per_restart: int = 600,
) -> WitnessResult:
    """Try seeded greedy-plus-min-conflicts search within a strict time budget.

    The greedy phase uses a most-constrained insertion order. Repair selects an
    event participating in a clash, minimizes its local conflict count, and
    validates the chosen change with the shared ``delta_total`` evaluator.
    """

    budget = min(60.0, max(0.0, time_limit_seconds))
    started = monotonic()
    deadline = started + budget
    rng = np.random.default_rng(seed)
    restarts = 0
    total_iterations = 0
    best_solution: Solution | None = None
    best_hv = float("inf")

    for restart in range(max_restarts):
        if monotonic() >= deadline:
            break
        restarts += 1
        solution = _greedy(problem, rng)
        current_hv = evaluate(problem, solution).hard_violations
        if current_hv < best_hv:
            best_solution, best_hv = solution.clone(), current_hv
        if current_hv == 0:
            # Exercise the same candidate-delta path used during repair, then
            # let the independent verifier arbitrate the witness.
            event = problem.events[0]
            placement = solution.placements[0]
            check = delta_total(
                problem,
                solution,
                Move("relocate", event.event_id, new_start=placement[0], new_room_idx=placement[1]),
            )
            report = verify(problem, solution)
            if check.legal and report.is_feasible:
                return WitnessResult(solution, 0, restarts, total_iterations, monotonic() - started)
            current_hv = report.hard_violations

        for _ in range(max_iterations_per_restart):
            if monotonic() >= deadline:
                break
            total_iterations += 1
            if current_hv == 0:
                break
            # A seeded random tie-break avoids deterministic cycling on plateaus.
            conflicted = conflict_events(problem, solution)
            if not conflicted:
                current_hv = evaluate(problem, solution).hard_violations
                break
            event_idx = conflicted[int(rng.integers(len(conflicted)))]
            event = problem.events[event_idx]
            old_placement = solution.placements[event_idx]
            old_local = clash_count_for(problem, solution, event_idx, old_placement)
            scored = [
                (clash_count_for(problem, solution, event_idx, placement), placement)
                for placement in problem.domains[event.event_id]
            ]
            min_local = min(score for score, _ in scored)
            candidates = [placement for score, placement in scored if score == min_local]
            # Randomly test tied minima; delta_total remains the authoritative
            # global hard-violation check before accepting a move.
            rng.shuffle(candidates)
            selected = None
            selected_delta = None
            for placement in candidates[: min(4, len(candidates))]:
                if placement == old_placement:
                    continue
                move = Move("relocate", event.event_id, new_start=placement[0], new_room_idx=placement[1])
                result = delta_total(problem, solution, move)
                if result.legal and result.new_hv <= current_hv:
                    selected, selected_delta = move, result
                    break
            if selected is None:
                # A random legal relocation permits escaping a local plateau,
                # but only accept it if it does not increase hard violations.
                alternative_indices = rng.permutation(len(problem.domains[event.event_id]))
                for candidate_idx in alternative_indices[: min(12, len(alternative_indices))]:
                    placement = problem.domains[event.event_id][int(candidate_idx)]
                    if placement == old_placement or clash_count_for(problem, solution, event_idx, placement) > old_local:
                        continue
                    move = Move("relocate", event.event_id, new_start=placement[0], new_room_idx=placement[1])
                    result = delta_total(problem, solution, move)
                    if result.legal and result.new_hv <= current_hv:
                        selected, selected_delta = move, result
                        break
            if selected is None or selected_delta is None:
                continue
            solution = apply_move(problem, solution, selected)
            current_hv = selected_delta.new_hv
            if current_hv < best_hv:
                best_solution, best_hv = solution.clone(), current_hv
            if current_hv == 0:
                report = verify(problem, solution)
                if report.is_feasible:
                    return WitnessResult(solution, 0, restarts, total_iterations, monotonic() - started)

    elapsed = monotonic() - started
    if best_solution is not None:
        best_hv = evaluate(problem, best_solution).hard_violations
    return WitnessResult(best_solution, int(best_hv if best_hv != float("inf") else 0), restarts, total_iterations, elapsed)
