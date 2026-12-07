"""Public solver API.  Spec 4/5/6/7 import these names unchanged."""

from __future__ import annotations

from .constructive import constructive_solution, greedy_solution, initial_population
from .ga import DEFAULT_PARAMS, resolve_params, solve, solve_from
from .ga_operators import (
    MUTATION_KINDS,
    RepairStats,
    copy_elites,
    crossover,
    diversity,
    elite_indices,
    mutate,
    mutation_probabilities,
    pick_parents,
    repair,
    roulette_select,
    section_block_children,
    tournament_select,
    uniform_children,
)
from .common import (
    DEFAULT_STREAM_NAMES,
    Budget,
    EvalCounter,
    LightOccupancy,
    ProgressEvent,
    SolveCallback,
    SolveResult,
    SolverContext,
    StopReason,
    build_context,
    conflict_event_indices,
    history_sample,
    make_streams,
    vector_clash_counts,
)

__all__ = [
    "DEFAULT_STREAM_NAMES", "Budget", "EvalCounter", "LightOccupancy", "ProgressEvent",
    "SolveCallback", "SolveResult", "SolverContext", "StopReason", "build_context",
    "DEFAULT_PARAMS", "MUTATION_KINDS", "RepairStats", "conflict_event_indices",
    "constructive_solution",
    "copy_elites", "crossover", "diversity", "elite_indices", "greedy_solution",
    "history_sample", "initial_population", "make_streams", "mutate",
    "mutation_probabilities", "pick_parents", "repair", "roulette_select",
    "resolve_params", "section_block_children", "solve", "solve_from",
    "tournament_select", "uniform_children", "vector_clash_counts",
]
