"""Spec 3 solver tests: shared infrastructure, constructive search and the GA."""

from __future__ import annotations

import numpy as np
import pytest

from timetabler.constraints import (
    SEPARABLE_TERMS,
    current_cost,
    evaluate,
    separable_soft_raw,
)
from timetabler.model import Solution, random_solution


def test_separable_terms_sum_to_full_evaluation(base_problem) -> None:
    """S3/S7/S8/S9/S11 must be exactly the sum of their per-event contributions."""

    for seed in range(200):
        solution = random_solution(base_problem, seed)
        breakdown = evaluate(base_problem, solution)
        for term in SEPARABLE_TERMS:
            total = sum(
                separable_soft_raw(base_problem, index, solution.placements[index])[term]
                for index in range(len(base_problem.events))
            )
            assert total == pytest.approx(breakdown.soft_raw[term], abs=1e-9, rel=1e-9), (
                f"{term} mismatch on seed {seed}: {total} != {breakdown.soft_raw[term]}"
            )


def test_current_cost_reads_cache_and_matches_evaluate(base_problem) -> None:
    """The O(1) cache read must agree with a full evaluation, cold or warm."""

    solution = random_solution(base_problem, 7)
    # Cold cache: current_cost must build it and return the same values.
    cold = current_cost(base_problem, solution)
    breakdown = evaluate(base_problem, solution)
    assert cold == (breakdown.total, breakdown.hard_violations)
    assert current_cost(base_problem, solution) == cold


def test_solution_from_placements_is_a_plain_uninitialised_solution() -> None:
    placements = [(0, 1), (2, 0)]
    solution = Solution.from_placements(placements)
    assert solution.placements == placements
    assert solution.placements is not placements
    assert solution._cache is None
    assert np.array_equal(np.asarray(solution.placements), np.asarray(placements))
