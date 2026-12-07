"""Public solver API.  Spec 4/5/6/7 import these names unchanged."""

from __future__ import annotations

from .constructive import constructive_solution, greedy_solution, initial_population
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
    "conflict_event_indices", "constructive_solution", "greedy_solution",
    "history_sample", "initial_population", "make_streams", "vector_clash_counts",
]
