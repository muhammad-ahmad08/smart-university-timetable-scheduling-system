"""Genetic Algorithm driver with the frozen shared solver signature.

The GA searches with Spec 2's objective and Spec 3's shared infrastructure only.
It returns a ``SolveResult``; persisting run records and plots is Spec 7's job.
"""

from __future__ import annotations

from copy import deepcopy
from math import ceil, isfinite
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

from timetabler.constraints import current_cost, evaluate
from timetabler.model import Problem, Solution, verify
from timetabler.solvers.common import (
    Budget,
    EvalCounter,
    LightOccupancy,
    ProgressEvent,
    SolveResult,
    SolverContext,
    StopReason,
    build_context,
    history_sample,
    make_streams,
)
from timetabler.solvers.constructive import initial_population as build_initial_population
from timetabler.solvers.ga_operators import (
    MUTATION_KINDS,
    copy_elites,
    crossover,
    diversity,
    elite_indices,
    mutate,
    pick_parents,
    repair,
)

DEFAULT_PARAMS: dict[str, Any] = {
    "population": 100,
    "generations": 500,
    "p_c": 0.8,
    "p_m": 0.02,
    "elite_frac": 0.05,
    "selection": "tournament",
    "tournament_k": 3,
    "crossover_mix": 0.5,
    "mutation_mix": {"relocate": 0.40, "room": 0.15, "day": 0.15, "swap": 0.20, "lab_swap": 0.10},
    "adaptive_mutation": False,
    "diversity_threshold": 0.02,
    "repair_steps": 20,
    "repair_fraction": 0.5,
    "constructive_fraction": 0.5,
    "constructive_rcl": 3,
    "time_budget_s": None,
    "max_evaluations": None,
    "stagnation_generations": 100,
    "callback_every": 1,
}


def resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Fill defaults, validate ranges and reject unknown keys.

    A misspelled key silently falling back to a default would corrupt an entire
    experiment sweep, so unknown keys are a hard error listing every offender.
    """

    supplied = {} if params is None else dict(params)
    unknown = sorted(set(supplied).difference(DEFAULT_PARAMS))
    if unknown:
        raise ValueError(f"unknown GA parameter(s): {', '.join(unknown)}")
    resolved = deepcopy(DEFAULT_PARAMS)
    resolved.update(supplied)

    resolved["population"] = _as_int("population", resolved["population"], 4)
    resolved["generations"] = _as_int("generations", resolved["generations"], 1)
    resolved["p_c"] = _as_float("p_c", resolved["p_c"], 0.0, 1.0)
    resolved["p_m"] = _as_float("p_m", resolved["p_m"], 0.0, 1.0)
    resolved["elite_frac"] = _as_float("elite_frac", resolved["elite_frac"], 0.0, 0.5)
    if resolved["selection"] not in {"tournament", "roulette"}:
        raise ValueError("selection must be 'tournament' or 'roulette'")
    resolved["tournament_k"] = _as_int("tournament_k", resolved["tournament_k"], 2)
    resolved["crossover_mix"] = _as_float("crossover_mix", resolved["crossover_mix"], 0.0, 1.0)
    resolved["mutation_mix"] = _validate_mutation_mix(resolved["mutation_mix"])
    if not isinstance(resolved["adaptive_mutation"], bool):
        raise ValueError("adaptive_mutation must be a bool")
    resolved["diversity_threshold"] = _as_float(
        "diversity_threshold", resolved["diversity_threshold"], 0.0, 1.0
    )
    resolved["repair_steps"] = _as_int("repair_steps", resolved["repair_steps"], 0)
    resolved["repair_fraction"] = _as_float("repair_fraction", resolved["repair_fraction"], 0.0, 1.0)
    resolved["constructive_fraction"] = _as_float(
        "constructive_fraction", resolved["constructive_fraction"], 0.0, 1.0
    )
    resolved["constructive_rcl"] = _as_int("constructive_rcl", resolved["constructive_rcl"], 1)
    resolved["time_budget_s"] = _as_optional_positive_float("time_budget_s", resolved["time_budget_s"])
    resolved["max_evaluations"] = _as_optional_int("max_evaluations", resolved["max_evaluations"], 1)
    resolved["stagnation_generations"] = _as_optional_int(
        "stagnation_generations", resolved["stagnation_generations"], 1
    )
    resolved["callback_every"] = _as_int("callback_every", resolved["callback_every"], 1)
    return resolved


def solve(
    problem: Problem,
    params: dict[str, Any],
    seed: int,
    callback: Callable[[ProgressEvent], bool] | None = None,
) -> SolveResult:
    """Run the GA with the frozen shared signature."""

    return solve_from(problem, params, seed, callback, initial_population=None)


def solve_from(
    problem: Problem,
    params: dict[str, Any],
    seed: int,
    callback: Callable[[ProgressEvent], bool] | None = None,
    *,
    initial_population: Sequence[Solution] | None = None,
) -> SolveResult:
    """Run the GA, optionally warm-started from existing solutions.

    ``solve`` is exactly ``solve_from(..., initial_population=None)``; keeping
    the extra argument keyword-only preserves the frozen public signature that
    Spec 4/5/6 rely on.
    """

    resolved = resolve_params(params)
    started = perf_counter()
    streams = make_streams(seed)
    context = build_context(problem)
    counter = EvalCounter()
    budget = Budget(resolved["time_budget_s"], resolved["max_evaluations"], counter)
    timing = {
        "init": 0.0,
        "selection": 0.0,
        "crossover": 0.0,
        "cache_build": 0.0,
        "mutation": 0.0,
        "repair": 0.0,
        "bookkeeping": 0.0,
    }
    operator_stats = _empty_operator_stats()

    stop_reason: StopReason | None = None
    best_solution: Solution | None = None
    best_total = float("inf")
    best_hv = float("inf")
    first_feasible_time: float | None = None
    first_feasible_evals: int | None = None
    first_feasible_row: int | None = None
    stagnation = 0
    p_m_effective = resolved["p_m"]

    init_started = perf_counter()
    population, warm_start_count, requested = _assemble_population(
        problem, context, resolved, streams, initial_population
    )
    costs: list[float] = []
    hvs: list[int] = []
    evaluated: list[Solution] = []
    for solution in population:
        breakdown = evaluate(problem, solution)
        counter.add_full()
        costs.append(breakdown.total)
        hvs.append(breakdown.hard_violations)
        evaluated.append(solution)
        if breakdown.hard_violations == 0 and first_feasible_time is None:
            first_feasible_time = budget.elapsed_s
            first_feasible_evals = counter.total
        if _is_better(breakdown.hard_violations, breakdown.total, best_hv, best_total):
            best_hv = float(breakdown.hard_violations)
            best_total = breakdown.total
            best_solution = solution.clone()
        reason = budget.exhausted()
        if reason is not None:
            stop_reason = reason
            break
    population = evaluated
    cost_array = np.asarray(costs, dtype=np.float64)
    hv_array = np.asarray(hvs, dtype=np.int64)
    last_diversity = diversity(problem, population)
    timing["init"] = perf_counter() - init_started
    init_stats = _init_stats(
        hvs, warm_start_count, requested, resolved["constructive_fraction"], len(population)
    )

    history: list[dict[str, float]] = []

    def append_row(generation: int) -> None:
        nonlocal first_feasible_row
        history.append(
            {
                "generation": float(generation),
                "evaluations": float(counter.total),
                "elapsed_s": budget.elapsed_s,
                "best_cost": float(best_total),
                "mean_cost": float(np.mean(cost_array)),
                "worst_cost": float(np.max(cost_array)),
                "best_hv": float(best_hv),
                "best_soft": float(best_total - context.hard_weight * best_hv),
                "diversity": float(last_diversity),
                "feasible_count": float(np.sum(hv_array == 0)),
            }
        )
        if first_feasible_row is None and best_hv == 0:
            first_feasible_row = len(history) - 1

    def emit(step: int) -> bool:
        if callback is None:
            return True
        event = ProgressEvent(
            algorithm="ga",
            step=step,
            elapsed_s=budget.elapsed_s,
            evaluations=counter.total,
            best_cost=float(best_total),
            best_hv=int(best_hv),
            best_soft=float(best_total - context.hard_weight * best_hv),
            current_cost=float(np.mean(cost_array)),
            extra={
                "worst": float(np.max(cost_array)),
                "diversity": float(last_diversity),
                "feasible_count": float(np.sum(hv_array == 0)),
                "p_m_effective": float(p_m_effective),
            },
        )
        return callback(event) is not False

    append_row(0)
    if stop_reason is None and not emit(0):
        stop_reason = "callback_stop"

    if stop_reason is None:
        previous_best = best_total
        for generation in range(1, resolved["generations"] + 1):
            p_m_effective = resolved["p_m"]
            if resolved["adaptive_mutation"] and last_diversity < resolved["diversity_threshold"]:
                p_m_effective = min(resolved["p_m"] * 3.0, 0.2)
            elite_count = (
                min(len(population), int(ceil(resolved["elite_frac"] * len(population))))
                if resolved["elite_frac"] > 0
                else 0
            )
            selection_started = perf_counter()
            elite_positions = elite_indices(cost_array, elite_count)
            elites = copy_elites(population, cost_array, elite_count)
            elite_costs = [costs[index] for index in elite_positions]
            elite_hvs = [hvs[index] for index in elite_positions]
            timing["selection"] += perf_counter() - selection_started

            children: list[Solution] = []
            child_costs: list[float] = []
            child_hvs: list[int] = []
            budget_stop: StopReason | None = None
            while len(elites) + len(children) < resolved["population"]:
                selection_started = perf_counter()
                parent_a_idx, parent_b_idx = pick_parents(cost_array, resolved, streams["selection"])
                timing["selection"] += perf_counter() - selection_started
                crossover_started = perf_counter()
                first, second, operator = crossover(
                    problem, population[parent_a_idx], population[parent_b_idx], resolved, streams["crossover"]
                )
                timing["crossover"] += perf_counter() - crossover_started
                operator_stats["crossovers_applied"][operator] = (
                    operator_stats["crossovers_applied"].get(operator, 0) + 1
                )
                for child in (first, second):
                    if len(elites) + len(children) >= resolved["population"]:
                        break
                    cache_started = perf_counter()
                    breakdown = evaluate(problem, child)
                    timing["cache_build"] += perf_counter() - cache_started
                    counter.add_full()
                    total = breakdown.total
                    hv = breakdown.hard_violations
                    if hv == 0 and first_feasible_time is None:
                        first_feasible_time = budget.elapsed_s
                        first_feasible_evals = counter.total
                    reason = budget.exhausted()
                    if reason is not None:
                        if hv == 0 and first_feasible_time is None:
                            first_feasible_time = budget.elapsed_s
                            first_feasible_evals = counter.total
                        if _is_better(hv, total, best_hv, best_total):
                            best_hv = float(hv)
                            best_total = total
                            best_solution = child.clone()
                        children.append(child)
                        child_costs.append(total)
                        child_hvs.append(hv)
                        budget_stop = reason
                        break

                    occupancy = LightOccupancy.from_cache(child._cache)
                    mutation_started = perf_counter()
                    mutate(
                        problem,
                        context,
                        child,
                        occupancy,
                        resolved,
                        streams["mutation"],
                        counter,
                        operator_stats,
                        p_m=p_m_effective,
                        budget=budget,
                    )
                    timing["mutation"] += perf_counter() - mutation_started
                    total, hv = current_cost(problem, child)
                    if (
                        budget.exhausted() is None
                        and resolved["repair_fraction"] > 0
                        and hv > 0
                    ):
                        if float(streams["repair"].random()) < resolved["repair_fraction"]:
                            operator_stats["repairs_attempted"] += 1
                            repair_started = perf_counter()
                            repair_stats = repair(
                                problem,
                                context,
                                child,
                                occupancy,
                                resolved["repair_steps"],
                                streams["repair"],
                                counter,
                                budget=budget,
                            )
                            timing["repair"] += perf_counter() - repair_started
                            operator_stats["repair_moves"] += repair_stats.moves
                            total, hv = current_cost(problem, child)
                            if repair_stats.hv_after == 0:
                                operator_stats["repairs_succeeded"] += 1
                    if hv == 0:
                        operator_stats["children_feasible_after_repair"] += 1
                        if first_feasible_time is None:
                            first_feasible_time = budget.elapsed_s
                            first_feasible_evals = counter.total
                    if _is_better(hv, total, best_hv, best_total):
                        best_hv = float(hv)
                        best_total = total
                        best_solution = child.clone()
                    children.append(child)
                    child_costs.append(total)
                    child_hvs.append(hv)
                    reason = budget.exhausted()
                    if reason is not None:
                        budget_stop = reason
                        break
                if budget_stop is not None:
                    break

            if budget_stop is not None:
                stop_reason = budget_stop
                append_row(generation)
                break

            population = elites + children
            costs = elite_costs + child_costs
            hvs = elite_hvs + child_hvs
            cost_array = np.asarray(costs, dtype=np.float64)
            hv_array = np.asarray(hvs, dtype=np.int64)
            bookkeeping_started = perf_counter()
            last_diversity = diversity(problem, population)
            append_row(generation)
            timing["bookkeeping"] += perf_counter() - bookkeeping_started

            if best_total < previous_best - 1e-12:
                stagnation = 0
                previous_best = best_total
            else:
                stagnation += 1

            if generation % resolved["callback_every"] == 0 and not emit(generation):
                stop_reason = "callback_stop"
                break
            if (
                resolved["stagnation_generations"] is not None
                and stagnation >= resolved["stagnation_generations"]
            ):
                stop_reason = "stagnation"
                break
        if stop_reason is None:
            stop_reason = "max_generations"

    if best_solution is None:
        raise RuntimeError("GA produced no evaluated individual")

    final_breakdown = evaluate(problem, best_solution)
    verification = verify(problem, best_solution)
    if final_breakdown.hard_violations != verification.hard_violations:
        raise AssertionError(
            "evaluate and verify disagree on hard violations: "
            f"{final_breakdown.hard_violations} != {verification.hard_violations}"
        )

    final_population_stats = {
        "best_cost": float(np.min(cost_array)) if len(cost_array) else float(best_total),
        "mean_cost": float(np.mean(cost_array)) if len(cost_array) else float(best_total),
        "worst_cost": float(np.max(cost_array)) if len(cost_array) else float(best_total),
        "best_hv": int(np.min(hv_array)) if len(hv_array) else int(best_hv),
        "feasible_count": int(np.sum(hv_array == 0)),
        "diversity": float(last_diversity),
    }
    extra = {
        "init_stats": init_stats,
        "operator_stats": operator_stats,
        "timing": timing,
        "final_population_stats": final_population_stats,
        "p_m_effective_last": float(p_m_effective),
        "warm_start_count": warm_start_count,
    }
    return SolveResult(
        algorithm="ga",
        best_solution=best_solution,
        best_cost=final_breakdown,
        verification=verification,
        feasible=verification.is_feasible,
        history=history_sample(history, 2000, first_feasible_row),
        runtime_s=perf_counter() - started,
        seed=int(seed),
        params=resolved,
        evaluations=counter.total,
        full_evaluations=counter.full,
        delta_evaluations=counter.delta,
        stop_reason=stop_reason,
        time_to_first_feasible_s=first_feasible_time,
        evals_to_first_feasible=first_feasible_evals,
        deterministic=stop_reason != "time_budget",
        extra=extra,
    )


def _assemble_population(
    problem: Problem,
    context: SolverContext,
    resolved: dict[str, Any],
    streams: dict[str, np.random.Generator],
    initial_population: Sequence[Solution] | None,
) -> tuple[list[Solution], int, int]:
    requested = resolved["population"]
    population: list[Solution] = []
    warm_start_count = 0
    if initial_population is not None:
        for solution in initial_population[:requested]:
            if len(solution.placements) != len(problem.events):
                raise ValueError("warm-start solution length does not match the problem")
            population.append(solution)
        warm_start_count = len(population)
    missing = requested - len(population)
    if missing > 0:
        population.extend(
            build_initial_population(problem, context, missing, resolved["constructive_fraction"], streams)
        )
    return population, warm_start_count, requested


def _init_stats(
    hvs: list[int],
    warm_start_count: int,
    requested: int,
    constructive_fraction: float,
    evaluated: int,
) -> dict[str, float]:
    if not hvs:
        return {}
    if warm_start_count:
        return {
            "warm_start_count": float(min(warm_start_count, evaluated)),
            "warm_start_mean_hv": float(np.mean(hvs[: min(warm_start_count, evaluated)])),
            "warm_start_min_hv": float(np.min(hvs[: min(warm_start_count, evaluated)])),
        }
    n_constructive = min(evaluated, int(ceil(constructive_fraction * requested)))
    constructive = hvs[:n_constructive]
    random_individuals = hvs[n_constructive:]
    stats = {"constructive_count": float(n_constructive)}
    if constructive:
        stats["constructive_mean_hv"] = float(np.mean(constructive))
        stats["constructive_min_hv"] = float(np.min(constructive))
    if random_individuals:
        stats["random_mean_hv"] = float(np.mean(random_individuals))
        stats["random_min_hv"] = float(np.min(random_individuals))
    return stats


def _empty_operator_stats() -> dict[str, Any]:
    return {
        "crossovers_applied": {"section_block": 0, "uniform": 0, "clone": 0},
        "mutations_applied": {kind: 0 for kind in MUTATION_KINDS},
        "mutation_failed": 0,
        "repairs_attempted": 0,
        "repairs_succeeded": 0,
        "repair_moves": 0,
        "children_feasible_after_repair": 0,
    }


def _is_better(hv: float, total: float, best_hv: float, best_total: float) -> bool:
    return hv < best_hv or (hv == best_hv and total < best_total - 1e-12)


def _as_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _as_float(name: str, value: Any, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def _as_optional_positive_float(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive number or None")
    value = float(value)
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive number or None")
    return value


def _as_optional_int(name: str, value: Any, minimum: int) -> int | None:
    if value is None:
        return None
    return _as_int(name, value, minimum)


def _validate_mutation_mix(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError("mutation_mix must be a dict of operator weights")
    unknown = sorted(set(value).difference(MUTATION_KINDS))
    if unknown:
        raise ValueError(f"unknown mutation_mix key(s): {', '.join(unknown)}")
    mix = {kind: 0.0 for kind in MUTATION_KINDS}
    for kind, weight in value.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float, np.integer, np.floating)):
            raise ValueError(f"mutation_mix[{kind!r}] must be a number")
        weight = float(weight)
        if not isfinite(weight) or weight < 0.0:
            raise ValueError(f"mutation_mix[{kind!r}] must be non-negative")
        mix[kind] = weight
    if sum(mix.values()) <= 0.0:
        raise ValueError("mutation_mix must have at least one positive weight")
    return mix


__all__ = ["DEFAULT_PARAMS", "resolve_params", "solve", "solve_from"]
