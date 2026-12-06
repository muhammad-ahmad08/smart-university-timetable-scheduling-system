"""Seeded feasibility witness smoke test required by Spec 2."""

from __future__ import annotations

from timetabler.data import load_dataset
from timetabler.model import build_problem, problem_stats, verify

from tests.helpers import feasibility_witness


def test_seeded_greedy_min_conflicts_finds_base_feasibility_witness() -> None:
    dataset, validation = load_dataset("data/base")
    assert dataset is not None, validation
    problem = build_problem(dataset)
    result = feasibility_witness(problem, seed=2026, time_limit_seconds=60.0)
    assert result.elapsed_seconds <= 60.0
    assert result.solution is not None, f"no candidate found; stats={problem_stats(problem)}"
    assert result.hard_violations == 0, (
        f"witness stopped at HV={result.hard_violations}; "
        f"room pressure={problem_stats(problem)['room_pressure']}"
    )
    assert verify(problem, result.solution).is_feasible
