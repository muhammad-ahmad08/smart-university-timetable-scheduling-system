"""Move evaluation contract; exact full recomputation is the reference oracle."""

from __future__ import annotations

from dataclasses import dataclass

from timetabler.model.solution import IllegalMoveError, Move, Solution, apply_move, is_legal_move

from .evaluator import CostBreakdown, evaluate


@dataclass(frozen=True)
class DeltaResult:
    """Cheap scalar view of an evaluated candidate move."""

    legal: bool
    d_total: float
    d_hv: int
    new_total: float
    new_hv: int


def delta(problem, solution: Solution, move: Move) -> CostBreakdown:
    """Return the full cost after a move without mutating the input solution."""

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    return evaluate(problem, apply_move(problem, solution, move))


def delta_total(problem, solution: Solution, move: Move) -> DeltaResult:
    """Return scalar cost differences; illegal moves are cheaply reported."""

    if not is_legal_move(problem, solution, move):
        current = evaluate(problem, solution)
        return DeltaResult(False, 0.0, 0, current.total, current.hard_violations)
    current = evaluate(problem, solution)
    candidate = evaluate(problem, apply_move(problem, solution, move))
    return DeltaResult(True, candidate.total - current.total, candidate.hard_violations - current.hard_violations, candidate.total, candidate.hard_violations)
