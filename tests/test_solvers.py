"""Spec 3 solver tests: shared infrastructure, constructive search and the GA."""

from __future__ import annotations

import json
from itertools import combinations
from math import ceil
from statistics import mean
from time import perf_counter
import warnings

import numpy as np
import pytest

from timetabler.data import Offering
from timetabler.model import Solution, build_cache, build_problem, random_solution, verify

from timetabler.constraints import (
    SEPARABLE_TERMS,
    clash_count_for,
    current_cost,
    evaluate,
    separable_soft_raw,
)
from timetabler.constraints.moves import _conflict_events_reference
from timetabler.model import Solution, build_cache, build_problem, random_solution, verify
from timetabler.solvers import (
    DEFAULT_PARAMS,
    Budget,
    EvalCounter,
    LightOccupancy,
    build_context,
    conflict_event_indices,
    constructive_solution,
    copy_elites,
    crossover,
    diversity,
    elite_indices,
    greedy_solution,
    history_sample,
    initial_population,
    make_streams,
    mutate,
    pick_parents,
    resolve_params,
    repair,
    roulette_select,
    section_block_children,
    solve,
    solve_from,
    tournament_select,
    vector_clash_counts,
)

MUTATION_MIX = {"relocate": 0.40, "room": 0.15, "day": 0.15, "swap": 0.20, "lab_swap": 0.10}


def _operator_params(**overrides):
    params = {
        "p_c": 0.8,
        "crossover_mix": 0.5,
        "p_m": 0.02,
        "selection": "tournament",
        "tournament_k": 3,
        "mutation_mix": dict(MUTATION_MIX),
    }
    params.update(overrides)
    return params


def _operator_stats():
    return {"mutations_applied": {}, "mutation_failed": 0}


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
    for seed in range(20):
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
    for seed in range(50):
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


def test_constructive_solutions_are_legal_and_reproducible(base_problem) -> None:
    context = build_context(base_problem)
    first = constructive_solution(base_problem, 5, 3, 0.1, context)
    second = constructive_solution(base_problem, 5, 3, 0.1, context)
    assert first.placements == second.placements
    assert all(
        placement in base_problem.domain_sets[index]
        for index, placement in enumerate(first.placements)
    )
    assert constructive_solution(base_problem, 6, 3, 0.1, context).placements != first.placements

    greedy_a = greedy_solution(base_problem, context)
    greedy_b = greedy_solution(base_problem, context)
    assert greedy_a.placements == greedy_b.placements
    assert constructive_solution(base_problem, 999, 1, 0.0, context).placements == greedy_a.placements


def test_constructive_beats_random_and_is_fast(base_problem) -> None:
    context = build_context(base_problem)
    started = perf_counter()
    constructive_hv = [
        evaluate(base_problem, constructive_solution(base_problem, seed, 3, 0.1, context)).hard_violations
        for seed in range(20)
    ]
    per_solution_s = (perf_counter() - started) / 20
    random_hv = [evaluate(base_problem, random_solution(base_problem, seed)).hard_violations for seed in range(20)]
    assert mean(constructive_hv) < mean(random_hv)
    assert per_solution_s < 1.0, f"constructive build took {per_solution_s:.3f}s"
    if per_solution_s > 0.25:
        warnings.warn(f"constructive build {per_solution_s:.3f}s exceeded the 0.25s target", stacklevel=2)


def test_initial_population_is_reproducible_and_sized(base_problem) -> None:
    context = build_context(base_problem)
    first = initial_population(base_problem, context, 20, 0.5, make_streams(3))
    second = initial_population(base_problem, context, 20, 0.5, make_streams(3))
    assert len(first) == 20
    assert ceil(0.5 * 20) == 10
    assert [solution.placements for solution in first] == [solution.placements for solution in second]
    constructive_hv = [evaluate(base_problem, solution).hard_violations for solution in first[:10]]
    random_hv = [evaluate(base_problem, solution).hard_violations for solution in first[10:]]
    assert mean(constructive_hv) < mean(random_hv)
    assert len(initial_population(base_problem, context, 7, 1.0, make_streams(4))) == 7


def test_tournament_selection_ties_and_elites(tiny_problem) -> None:
    costs = np.array([5.0, 1.0, 3.0, 1.0, 4.0])
    rng = np.random.default_rng(0)
    assert tournament_select(costs, 5, rng) == 1
    assert tournament_select(np.array([2.0, 2.0]), 2, np.random.default_rng(1)) == 0
    assert elite_indices(costs, 2) == [1, 3]
    population = [random_solution(tiny_problem, seed) for seed in range(5)]
    elites = copy_elites(population, costs, 2)
    assert [elite.placements for elite in elites] == [
        population[1].placements,
        population[3].placements,
    ]


def test_roulette_favours_lower_cost() -> None:
    rng = np.random.default_rng(2)
    costs = np.array([1.0, 100.0])
    counts = [0, 0]
    for _ in range(10_000):
        counts[roulette_select(costs, rng)] += 1
    assert counts[0] > 7_000
    assert counts[0] + counts[1] == 10_000


def test_pick_parents_returns_distinct_indices(tiny_problem) -> None:
    costs = np.array([3.0, 2.0, 1.0, 4.0])
    rng = np.random.default_rng(5)
    for _ in range(100):
        first, second = pick_parents(costs, _operator_params(), rng)
        assert first != second
        assert 0 <= first < len(costs) and 0 <= second < len(costs)


def test_crossover_children_are_in_domain_and_parent_genes(tiny_problem) -> None:
    parent_a = random_solution(tiny_problem, 10)
    parent_b = random_solution(tiny_problem, 11)
    params = _operator_params(p_c=1.0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        first, second, operator = crossover(tiny_problem, parent_a, parent_b, params, rng)
        assert operator in {"section_block", "uniform"}
        for child in (first, second):
            for index, placement in enumerate(child.placements):
                assert placement in tiny_problem.domain_sets[index]
                assert placement in (parent_a.placements[index], parent_b.placements[index])


def test_crossover_pc_zero_clones_and_mix_selects_operator(tiny_problem) -> None:
    parent_a = random_solution(tiny_problem, 20)
    parent_b = random_solution(tiny_problem, 21)
    first, second, operator = crossover(
        tiny_problem, parent_a, parent_b, _operator_params(p_c=0.0), np.random.default_rng(0)
    )
    assert operator == "clone"
    assert first.placements == parent_a.placements
    assert second.placements == parent_b.placements
    _, _, operator = crossover(
        tiny_problem, parent_a, parent_b, _operator_params(p_c=1.0, crossover_mix=1.0), np.random.default_rng(0)
    )
    assert operator == "section_block"
    _, _, operator = crossover(
        tiny_problem, parent_a, parent_b, _operator_params(p_c=1.0, crossover_mix=0.0), np.random.default_rng(0)
    )
    assert operator == "uniform"


def test_section_block_follows_any_section_rule(tiny_problem, tiny_dataset) -> None:
    parent_a = random_solution(tiny_problem, 30)
    parent_b = random_solution(tiny_problem, 31)
    sections = frozenset({"SEC-A"})
    first, second = section_block_children(tiny_problem, parent_a, parent_b, sections)
    for index, event in enumerate(tiny_problem.events):
        take_b = "SEC-A" in event.section_ids
        assert first.placements[index] == (parent_b if take_b else parent_a).placements[index]
        assert second.placements[index] == (parent_a if take_b else parent_b).placements[index]

    shared = tiny_dataset.model_copy(
        update={
            "offerings": [
                *tiny_dataset.offerings,
                Offering(
                    offering_id="O-SH",
                    course_id="C-A",
                    section_ids=["SEC-A", "SEC-B"],
                    teacher_id="T-A",
                ),
            ]
        }
    )
    problem = build_problem(shared)
    shared_event = next(event for event in problem.events if event.event_id == "O-SH-S1")
    shared_index = problem.event_index[shared_event.event_id]
    parent_a = random_solution(problem, 32)
    parent_b = random_solution(problem, 33)
    first, _ = section_block_children(problem, parent_a, parent_b, frozenset({"SEC-A"}))
    assert first.placements[shared_index] == parent_b.placements[shared_index]


def test_mutation_zero_probability_is_a_no_op(tiny_problem) -> None:
    solution = random_solution(tiny_problem, 40)
    evaluate(tiny_problem, solution)
    context = build_context(tiny_problem)
    occupancy = LightOccupancy.from_solution(tiny_problem, solution)
    counter = EvalCounter()
    stats = _operator_stats()
    before = list(solution.placements)
    mutate(tiny_problem, context, solution, occupancy, _operator_params(p_m=0.0), np.random.default_rng(0), counter, stats)
    assert solution.placements == before
    assert counter.total == 0
    assert stats["mutations_applied"] == {}


def test_mutation_stays_in_domain_and_keeps_cache_fresh(tiny_problem) -> None:
    solution = random_solution(tiny_problem, 41)
    evaluate(tiny_problem, solution)
    context = build_context(tiny_problem)
    occupancy = LightOccupancy.from_solution(tiny_problem, solution)
    counter = EvalCounter()
    stats = _operator_stats()
    mutate(tiny_problem, context, solution, occupancy, _operator_params(p_m=1.0), np.random.default_rng(1), counter, stats)
    assert counter.delta > 0
    assert all(placement in tiny_problem.domain_sets[index] for index, placement in enumerate(solution.placements))
    fresh = build_cache(tiny_problem, solution)
    assert np.array_equal(solution._cache.teacher_occ, fresh.teacher_occ)
    assert np.array_equal(solution._cache.section_occ, fresh.section_occ)
    assert np.array_equal(solution._cache.room_occ, fresh.room_occ)
    assert solution._cache.signature == fresh.signature


def test_mutation_zero_weight_kinds_are_never_used(tiny_problem) -> None:
    solution = random_solution(tiny_problem, 42)
    evaluate(tiny_problem, solution)
    context = build_context(tiny_problem)
    occupancy = LightOccupancy.from_solution(tiny_problem, solution)
    stats = _operator_stats()
    mix = {"relocate": 0.0, "room": 1.0, "day": 0.0, "swap": 0.0, "lab_swap": 0.0}
    mutate(
        tiny_problem,
        context,
        solution,
        occupancy,
        _operator_params(p_m=1.0, mutation_mix=mix),
        np.random.default_rng(2),
        EvalCounter(),
        stats,
    )
    assert stats["mutations_applied"].get("room", 0) > 0
    assert set(stats["mutations_applied"]).issubset({"room", "relocate"})


def test_mutation_lab_swap_falls_back_on_theory_events(tiny_problem) -> None:
    solution = random_solution(tiny_problem, 43)
    evaluate(tiny_problem, solution)
    context = build_context(tiny_problem)
    occupancy = LightOccupancy.from_solution(tiny_problem, solution)
    stats = _operator_stats()
    mix = {"relocate": 0.0, "room": 0.0, "day": 0.0, "swap": 0.0, "lab_swap": 1.0}
    mutate(
        tiny_problem,
        context,
        solution,
        occupancy,
        _operator_params(p_m=1.0, mutation_mix=mix),
        np.random.default_rng(3),
        EvalCounter(),
        stats,
    )
    assert stats["mutations_applied"].get("relocate", 0) > 0
    assert all(placement in tiny_problem.domain_sets[index] for index, placement in enumerate(solution.placements))


def test_repair_removes_hand_built_clash(tiny_problem) -> None:
    solution = random_solution(tiny_problem, 50)
    shared_placement = next(
        placement
        for placement in tiny_problem.domains[tiny_problem.events[0].event_id]
        if placement in tiny_problem.domain_sets[1]
    )
    solution.placements[0] = shared_placement
    solution.placements[1] = shared_placement
    evaluate(tiny_problem, solution)
    context = build_context(tiny_problem)
    occupancy = LightOccupancy.from_solution(tiny_problem, solution)
    stats = repair(tiny_problem, context, solution, occupancy, 20, np.random.default_rng(0), EvalCounter())
    assert stats.hv_before > 0
    assert stats.hv_after == 0
    assert stats.moves <= stats.steps <= 20


def test_repair_never_increases_hv_over_random_children(tiny_problem) -> None:
    context = build_context(tiny_problem)
    rng = np.random.default_rng(3)
    for seed in range(200):
        solution = random_solution(tiny_problem, seed)
        evaluate(tiny_problem, solution)
        occupancy = LightOccupancy.from_solution(tiny_problem, solution)
        stats = repair(tiny_problem, context, solution, occupancy, 5, rng, EvalCounter())
        assert stats.hv_after <= stats.hv_before


def test_repair_is_deterministic_given_its_stream(tiny_problem) -> None:
    solution = random_solution(tiny_problem, 51)
    shared_placement = next(
        placement
        for placement in tiny_problem.domains[tiny_problem.events[0].event_id]
        if placement in tiny_problem.domain_sets[1]
    )
    solution.placements[0] = shared_placement
    solution.placements[1] = shared_placement
    context = build_context(tiny_problem)

    def run():
        state = solution.clone()
        evaluate(tiny_problem, state)
        occupancy = LightOccupancy.from_solution(tiny_problem, state)
        stats = repair(tiny_problem, context, state, occupancy, 10, np.random.default_rng(9), EvalCounter())
        return state.placements, stats

    assert run() == run()


def test_diversity_matches_bruteforce_hamming(tiny_problem) -> None:
    population = [random_solution(tiny_problem, seed) for seed in range(6)]
    event_count = len(tiny_problem.events)
    brute = mean(
        sum(first.placements[i] != second.placements[i] for i in range(event_count)) / event_count
        for first, second in combinations(population, 2)
    )
    assert diversity(tiny_problem, population) == pytest.approx(brute, abs=1e-12)
    assert diversity(tiny_problem, [population[0]] * 3) == 0.0
    assert 0.0 < diversity(tiny_problem, population) <= 1.0


def test_resolve_params_defaults_and_validation() -> None:
    assert resolve_params(None) == DEFAULT_PARAMS
    assert DEFAULT_PARAMS["population"] == 50
    assert DEFAULT_PARAMS["repair_fraction"] == 0.5
    assert json.dumps(resolve_params(None))
    with pytest.raises(ValueError, match="p_mutaton"):
        resolve_params({"p_mutaton": 0.1})
    with pytest.raises(ValueError):
        resolve_params({"p_m": 1.5})
    with pytest.raises(ValueError):
        resolve_params({"population": 3})
    with pytest.raises(ValueError):
        resolve_params({"mutation_mix": {"relocate": 0.0}})
    with pytest.raises(ValueError):
        resolve_params({"selection": "rank"})
    with pytest.raises(ValueError):
        resolve_params({"mutation_mix": {"teleport": 1.0}})
    assert resolve_params({"elite_frac": 0.0})["elite_frac"] == 0.0


def test_ga_is_deterministic_for_the_same_seed(tiny_problem) -> None:
    params = {"population": 20, "generations": 15, "stagnation_generations": None}
    first = solve(tiny_problem, params, seed=0)
    second = solve(tiny_problem, params, seed=0)
    assert first.best_solution.placements == second.best_solution.placements
    assert first.evaluations == second.evaluations
    strip = lambda rows: [{key: value for key, value in row.items() if key != "elapsed_s"} for row in rows]
    assert strip(first.history) == strip(second.history)
    other = solve(tiny_problem, params, seed=1)
    assert other.history[0]["mean_cost"] != first.history[0]["mean_cost"]


def test_ga_time_budget_is_flagged_non_deterministic(tiny_problem) -> None:
    result = solve(
        tiny_problem,
        {"population": 8, "generations": 10_000, "time_budget_s": 0.01},
        seed=0,
    )
    assert result.stop_reason == "time_budget"
    assert result.deterministic is False


def test_ga_stop_reasons(tiny_problem) -> None:
    max_generations = solve(
        tiny_problem,
        {"population": 8, "generations": 2, "stagnation_generations": None},
        seed=0,
    )
    assert max_generations.stop_reason == "max_generations"
    assert len(max_generations.history) == 3

    exact = solve(
        tiny_problem,
        {"population": 4, "generations": 100, "max_evaluations": 10, "stagnation_generations": None},
        seed=0,
    )
    assert exact.stop_reason == "max_evaluations"
    assert exact.evaluations == 10

    stagnant = solve(
        tiny_problem,
        {
            "population": 4,
            "generations": 50,
            "p_c": 0.0,
            "p_m": 0.0,
            "elite_frac": 0.0,
            "repair_fraction": 0.0,
            "stagnation_generations": 2,
        },
        seed=0,
    )
    assert stagnant.stop_reason == "stagnation"

    stopped = solve(
        tiny_problem,
        {"population": 4, "generations": 5},
        seed=0,
        callback=lambda event: False,
    )
    assert stopped.stop_reason == "callback_stop"

    continued = solve(
        tiny_problem,
        {"population": 4, "generations": 1, "stagnation_generations": None},
        seed=0,
        callback=lambda event: None,
    )
    assert continued.stop_reason == "max_generations"

    with pytest.raises(RuntimeError, match="boom"):
        solve(
            tiny_problem,
            {"population": 4, "generations": 1},
            seed=0,
            callback=lambda event: (_ for _ in ()).throw(RuntimeError("boom")),
        )


def test_ga_result_schema_and_history_invariants(tiny_problem) -> None:
    params = {"population": 10, "generations": 6, "stagnation_generations": None}
    result = solve(tiny_problem, params, seed=0)
    for field in (
        "algorithm", "best_solution", "best_cost", "verification", "feasible",
        "history", "runtime_s", "seed", "params", "evaluations",
        "full_evaluations", "delta_evaluations", "stop_reason",
        "time_to_first_feasible_s", "evals_to_first_feasible", "deterministic",
        "extra",
    ):
        assert hasattr(result, field), field
    assert result.algorithm == "ga"
    assert isinstance(result.history, list)
    assert isinstance(result.params, dict)
    assert result.evaluations == result.full_evaluations + result.delta_evaluations
    assert result.best_cost.total == pytest.approx(evaluate(tiny_problem, result.best_solution).total)
    assert result.feasible == result.verification.is_feasible
    assert result.params == resolve_params(params)
    assert result.best_solution.placements == [
        placement for placement in result.best_solution.placements
    ]
    best_costs = [row["best_cost"] for row in result.history]
    assert all(later <= earlier + 1e-9 for earlier, later in zip(best_costs, best_costs[1:]))
    assert len(result.history) <= 2000
    assert result.history[0]["generation"] == 0.0
    assert result.history[-1]["generation"] == 6.0
    payload = result.to_dict()
    serialised = json.dumps(payload)
    assert "placements" not in serialised
    assert payload["evaluations"] == result.evaluations
    assert verify(tiny_problem, result.best_solution).is_feasible == result.feasible


def test_ga_warm_start_pads_and_truncates(tiny_problem) -> None:
    warm = constructive_solution(tiny_problem, seed=1)
    padded = solve_from(
        tiny_problem,
        {"population": 6, "generations": 1, "stagnation_generations": None},
        seed=0,
        initial_population=[warm],
    )
    assert padded.extra["warm_start_count"] == 1
    assert len(padded.best_solution.placements) == len(tiny_problem.events)
    truncated = solve_from(
        tiny_problem,
        {"population": 4, "generations": 1, "stagnation_generations": None},
        seed=0,
        initial_population=[random_solution(tiny_problem, seed) for seed in range(5)],
    )
    assert truncated.extra["warm_start_count"] == 4


def test_ga_ablations_run(tiny_problem) -> None:
    no_elites = solve(
        tiny_problem,
        {"population": 8, "generations": 3, "elite_frac": 0.0, "stagnation_generations": None},
        seed=0,
    )
    assert no_elites.best_cost.hard_violations >= 0
    roulette = solve(
        tiny_problem,
        {"population": 8, "generations": 3, "selection": "roulette", "stagnation_generations": None},
        seed=0,
    )
    assert roulette.stop_reason == "max_generations"
    identical = [random_solution(tiny_problem, 0) for _ in range(4)]
    adaptive = solve_from(
        tiny_problem,
        {
            "population": 4,
            "generations": 1,
            "adaptive_mutation": True,
            "p_m": 0.02,
            "stagnation_generations": None,
        },
        seed=0,
        initial_population=identical,
    )
    assert adaptive.extra["p_m_effective_last"] == pytest.approx(0.06)


def test_ga_reaches_feasibility_on_tiny_dataset(tiny_problem) -> None:
    result = solve(
        tiny_problem,
        {"population": 20, "generations": 30, "stagnation_generations": None},
        seed=0,
    )
    assert result.best_cost.hard_violations == 0
    assert result.feasible
    assert verify(tiny_problem, result.best_solution).is_feasible


def test_mutation_lab_swap_falls_back_without_labs(tiny_dataset) -> None:
    theory_ids = {course.course_id for course in tiny_dataset.courses.values() if course.type != "lab"}
    dataset = tiny_dataset.model_copy(
        update={
            "courses": {
                course_id: course
                for course_id, course in tiny_dataset.courses.items()
                if course_id in theory_ids
            },
            "offerings": [offering for offering in tiny_dataset.offerings if offering.course_id in theory_ids],
        }
    )
    problem = build_problem(dataset)
    solution = random_solution(problem, 0)
    evaluate(problem, solution)
    context = build_context(problem)
    occupancy = LightOccupancy.from_solution(problem, solution)
    stats = _operator_stats()
    mix = {"relocate": 0.0, "room": 0.0, "day": 0.0, "swap": 0.0, "lab_swap": 1.0}
    mutate(
        problem,
        context,
        solution,
        occupancy,
        _operator_params(p_m=1.0, mutation_mix=mix),
        np.random.default_rng(0),
        EvalCounter(),
        stats,
    )
    assert stats["mutations_applied"].get("lab_swap", 0) == 0
    assert sum(stats["mutations_applied"].values()) + stats["mutation_failed"] == len(problem.events)
    assert all(placement in problem.domain_sets[index] for index, placement in enumerate(solution.placements))


def test_repair_fraction_zero_records_zero_attempts(tiny_problem) -> None:
    result = solve(
        tiny_problem,
        {
            "population": 8,
            "generations": 3,
            "repair_fraction": 0.0,
            "stagnation_generations": None,
        },
        seed=0,
    )
    assert result.extra["operator_stats"]["repairs_attempted"] == 0
    assert result.extra["operator_stats"]["repairs_succeeded"] == 0
    assert result.extra["operator_stats"]["repair_moves"] == 0


@pytest.mark.slow
def test_base_run_is_verified_and_reports(base_problem) -> None:
    result = solve(
        base_problem,
        {
            "population": 50,
            "generations": 100_000,
            "max_evaluations": 16_000,
            "stagnation_generations": None,
        },
        seed=0,
    )
    assert result.best_cost.hard_violations == result.verification.hard_violations
    assert result.feasible == result.verification.is_feasible
    assert result.evaluations == 16_000
    print(
        "base run:",
        "generations=", int(result.history[-1]["generation"]),
        "hv=", result.best_cost.hard_violations,
        "cost=", round(result.best_cost.total, 3),
        "stop=", result.stop_reason,
    )
    print("operator stats:", result.extra["operator_stats"])
