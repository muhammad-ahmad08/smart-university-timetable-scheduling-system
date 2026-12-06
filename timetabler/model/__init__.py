"""Public Spec 2 model API."""

from .domain import DomainExplanation, EmptyDomainError, explain_domain, most_constrained_order
from .events import Event, expand_events
from .problem import Problem, ProblemBuildError, build_problem, problem_stats
from .solution import (
    EvalCache,
    IllegalMoveError,
    Move,
    MoveKind,
    Placement,
    Solution,
    UndoToken,
    apply_move,
    apply_move_inplace,
    build_cache,
    is_legal_move,
    random_solution,
    undo_move,
)
from .verify import VerificationReport, Violation, verify

__all__ = [
    "DomainExplanation", "EmptyDomainError", "EvalCache", "Event", "IllegalMoveError",
    "Move", "MoveKind", "Placement", "Problem", "ProblemBuildError", "Solution",
    "UndoToken", "VerificationReport", "Violation", "apply_move", "apply_move_inplace",
    "build_cache", "build_problem", "expand_events", "explain_domain", "is_legal_move",
    "most_constrained_order", "problem_stats", "random_solution", "undo_move", "verify",
]
