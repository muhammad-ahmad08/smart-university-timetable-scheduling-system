"""Public Spec 2 constraint and evaluation API."""

from .delta import DeltaResult, delta, delta_total
from .evaluator import CostBreakdown, PROFILES, current_cost, evaluate
from .explain import PenaltyNote, explain_event
from .hard import HardRule, MaxDailySlotsRule
from .moves import (
    clash_count_for,
    conflict_events,
    conflict_indices_from_occupancy,
    move_effects,
    sample_legal_move,
)
from .soft import SEPARABLE_TERMS, separable_soft_raw
from timetabler.model.problem import reweight
from timetabler.model.solution import apply_move

__all__ = [
    "CostBreakdown", "DeltaResult", "HardRule", "MaxDailySlotsRule", "PROFILES",
    "PenaltyNote", "SEPARABLE_TERMS", "apply_move", "clash_count_for", "conflict_events",
    "conflict_indices_from_occupancy", "current_cost", "delta", "delta_total",
    "evaluate", "explain_event", "move_effects", "reweight", "sample_legal_move",
    "separable_soft_raw",
]
