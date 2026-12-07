"""Spec 3 solver tests: shared infrastructure, constructive search and the GA."""

from __future__ import annotations

import numpy as np
import pytest

from timetabler.constraints import (
    SEPARABLE_TERMS,
    clash_count_for,
    current_cost,
    evaluate,
    separable_soft_raw,
)
from timetabler.constraints.moves import _conflict_events_reference
from timetabler.model import Solution, random_solution
from timetabler.solvers import (
    Budget,
    EvalCounter,
    LightOccupancy,
    build_context,
    conflict_event_indices,
    history_sample,
    make_streams,
    vector_clash_counts,
)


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


def test_dom_static_matches_scalar_separable_cost(base_problem) -> None:
    """The vectorised context must equal the scalar reference for every placement."""

    context = build_context(base_problem)
    weights = base_problem.config.weights
    norms = base_problem.soft_norms
    for event_idx, event in enumerate(base_problem.events):
        for candidate_idx, placement in enumerate(base_problem.domains[event.event_id]):
            raw = separable_soft_raw(base_problem, event_idx, placement)
            expected = sum(weights[term] * raw[term] / norms[term] for term in SEPARABLE_TERMS)
            assert context.dom_static[event_idx][candidate_idx] == pytest.approx(
                expected, abs=1e-9, rel=1e-9
            )


def test_vector_clash_counts_matches_clash_count_for(base_problem) -> None:
    """Every placement's marginal H1/H2/H4 count must match Spec 2's reference."""

    context = build_context(base_problem)
    rng = np.random.default_rng(11)
    for seed in range(5):
        solution = random_solution(base_problem, seed)
        occupancy = LightOccupancy.from_solution(base_problem, solution)
        sampled = rng.choice(len(base_problem.events), size=8, replace=False)
        for event_idx in sampled:
            event_idx = int(event_idx)
            counts = vector_clash_counts(
                context, occupancy, event_idx, exclude_current=solution.placements[event_idx]
            )
            for candidate_idx, placement in enumerate(base_problem.domains[base_problem.events[event_idx].event_id]):
                assert int(counts[candidate_idx]) == clash_count_for(
                    base_problem, solution, event_idx, placement
                ), f"seed {seed}, event {event_idx}, placement {placement}"


def test_conflict_event_indices_matches_pairwise_reference(base_problem, near_feasible_solution) -> None:
    """The solver-local conflict scan must agree with the O(n^2) oracle."""

    context = build_context(base_problem)
    for seed in range(20):
        solution = random_solution(base_problem, seed)
        occupancy = LightOccupancy.from_solution(base_problem, solution)
        assert conflict_event_indices(base_problem, context, occupancy, solution) == _conflict_events_reference(
            base_problem, solution
        )
    occupancy = LightOccupancy.from_solution(base_problem, near_feasible_solution)
    assert conflict_event_indices(base_problem, context, occupancy, near_feasible_solution) == _conflict_events_reference(
        base_problem, near_feasible_solution
    )


def test_make_streams_are_seeded_and_independent() -> None:
    first = make_streams(42)
    second = make_streams(42)
    third = make_streams(43)
    assert set(first) == {"init", "selection", "crossover", "mutation", "repair"}
    for name in first:
        assert first[name].integers(0, 10**9, size=5).tolist() == second[name].integers(0, 10**9, size=5).tolist()
    assert first["init"].integers(0, 10**9, size=5).tolist() != third["init"].integers(0, 10**9, size=5).tolist()
    assert first["init"].integers(0, 10**9, size=5).tolist() != first["mutation"].integers(0, 10**9, size=5).tolist()


def test_history_sample_keeps_boundaries_and_feasible_row() -> None:
    rows = [{"generation": float(index)} for index in range(5000)]
    sampled = history_sample(rows, max_rows=100, first_feasible_row=1234)
    assert len(sampled) <= 100
    assert sampled[0] == rows[0]
    assert sampled[-1] == rows[-1]
    assert any(row["generation"] == 1234.0 for row in sampled)
    assert sampled == sorted(sampled, key=lambda row: row["generation"])
    assert history_sample(rows[:10], max_rows=100) == rows[:10]


def test_eval_counter_and_budget_priority() -> None:
    counter = EvalCounter()
    counter.add_full(2)
    counter.add_delta(3)
    assert counter.total == 5
    assert Budget(None, 5, counter).exhausted() == "max_evaluations"
    assert Budget(0.0, None, counter).exhausted() == "time_budget"
    assert Budget(0.0, 5, counter).exhausted() == "max_evaluations"
    assert Budget(60.0, 50, counter).exhausted() is None
