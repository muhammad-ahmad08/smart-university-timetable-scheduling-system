#!/usr/bin/env python3
"""Manual profiling harness for the Spec 3 GA.

Deliberately not a pytest test: wall-clock assertions make CI flaky.  Run it
after any performance change and record the numbers in ``docs/decisions.md``.

    python scripts/profile_ga.py --time-budget 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timetabler.constraints import evaluate
from timetabler.data import load_dataset
from timetabler.model import build_problem
from timetabler.solvers import (
    DEFAULT_PARAMS,
    EvalCounter,
    LightOccupancy,
    build_context,
    constructive_solution,
    make_streams,
    repair,
    solve,
)
from timetabler.solvers.constructive import initial_population as build_initial_population


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _print_result(label: str, result) -> None:
    history = result.history
    last_generation = int(history[-1]["generation"]) if history else 0
    first_feasible = next(
        (int(row["generation"]) for row in history if float(row["best_hv"]) == 0.0),
        None,
    )
    print(f"--- {label} ---")
    print(f"  stop_reason            : {result.stop_reason}")
    print(f"  generations_reached    : {last_generation}")
    print(f"  best_hv                : {result.best_cost.hard_violations}")
    print(f"  best_hv_after_gen_0    : {int(history[0]['best_hv']) if history else 'n/a'}")
    print(f"  first_feasible_gen     : {first_feasible}")
    print(f"  best_cost              : {_fmt(result.best_cost.total)}")
    print(f"  evaluations            : {result.evaluations} (full={result.full_evaluations}, delta={result.delta_evaluations})")
    print(f"  runtime_s              : {_fmt(result.runtime_s)}")
    print(f"  per_phase_s            : {{"
          + ", ".join(f"'{key}': {value:.2f}" for key, value in result.extra["timing"].items())
          + "}")
    print(f"  init_stats             : {json.dumps(result.extra['init_stats'], sort_keys=True)}")
    print(f"  operator_stats         : {json.dumps(result.extra['operator_stats'], sort_keys=True)}")
    print()


def _constructive_diagnostic(problem, population_size: int, repair_steps: int, seed: int) -> dict:
    """Measure constructive seeding and one repair pass over it (generation 0)."""

    context = build_context(problem)
    streams = make_streams(seed)
    population = build_initial_population(problem, context, population_size, 1.0, streams)
    before: list[int] = []
    after: list[int] = []
    repair_times: list[float] = []
    for index, solution in enumerate(population):
        breakdown = evaluate(problem, solution)
        before.append(breakdown.hard_violations)
        occupancy = LightOccupancy.from_solution(problem, solution)
        started = perf_counter()
        stats = repair(
            problem,
            context,
            solution,
            occupancy,
            repair_steps,
            np.random.default_rng(seed * 1_000_003 + index),
            EvalCounter(),
        )
        repair_times.append(perf_counter() - started)
        after.append(stats.hv_after)
    return {
        "population": population_size,
        "repair_steps": repair_steps,
        "constructive_mean_hv": float(np.mean(before)),
        "constructive_min_hv": int(np.min(before)),
        "repaired_mean_hv": float(np.mean(after)),
        "repaired_min_hv": int(np.min(after)),
        "repaired_feasible": int(np.sum(np.asarray(after) == 0)),
        "repair_mean_ms": float(np.mean(repair_times) * 1000.0),
    }


def _timing_diagnostic(problem, context, population_size: int, seed: int) -> dict:
    """Time the pieces that dominate a generation on the given problem."""

    sample = constructive_solution(problem, seed, 3, 0.1, context)
    evaluate_started = perf_counter()
    evaluate(problem, sample)
    evaluate_ms = (perf_counter() - evaluate_started) * 1000.0

    build_times: list[float] = []
    for offset in range(3):
        started = perf_counter()
        constructive_solution(problem, seed + offset, 3, 0.1, context)
        build_times.append(perf_counter() - started)

    started = perf_counter()
    result = solve(
        problem,
        {
            "population": population_size,
            "generations": 1,
            "stagnation_generations": None,
        },
        seed=seed,
    )
    total_s = perf_counter() - started
    return {
        "evaluate_ms": evaluate_ms,
        "constructive_ms": float(np.mean(build_times) * 1000.0),
        "one_generation_total_s": total_s,
        "one_generation_phases_s": result.extra["timing"],
        "one_generation_hv": result.best_cost.hard_violations,
        "context_ms": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/base")
    parser.add_argument("--scaled-dataset", default="data/scaled_150")
    parser.add_argument("--time-budget", type=float, default=60.0)
    parser.add_argument("--repair-budget", type=float, default=None)
    parser.add_argument("--feasibility-budget", type=float, default=None)
    parser.add_argument("--populations", type=int, nargs="+", default=[50, 100])
    parser.add_argument("--repair-fractions", type=float, nargs="+", default=[0.0, 0.25, 0.5])
    parser.add_argument("--sweep-population", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--feasibility-seeds", type=int, default=10)
    parser.add_argument("--repair-steps", type=int, default=20)
    parser.add_argument("--skip-scaled", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    repair_budget = args.time_budget if args.repair_budget is None else args.repair_budget
    feasibility_budget = args.time_budget if args.feasibility_budget is None else args.feasibility_budget

    dataset, _ = load_dataset(args.dataset)
    problem = build_problem(dataset)
    print("=" * 78)
    print(f"GA profile: dataset={args.dataset} events={len(problem.events)} "
          f"time_budget={args.time_budget:g}s")
    print("=" * 78)
    print()

    context_started = perf_counter()
    context = build_context(problem)
    context_ms = (perf_counter() - context_started) * 1000.0
    print(f"build_context: {context_ms:.1f} ms (events={len(problem.events)}, rooms={len(problem.room_ids)})")
    print()

    print("=== constructive seeding ===")
    seed_stats = _constructive_diagnostic(problem, args.sweep_population, args.repair_steps, 0)
    for key, value in seed_stats.items():
        print(f"  {key:24s}: {value:.3f}" if isinstance(value, float) else f"  {key:24s}: {value}")
    print()
    print("=== constructive seeding + one repair pass (generation 0) ===")
    print(f"  reaches HV 0: {seed_stats['repaired_feasible']}/{seed_stats['population']} individuals; "
          f"mean HV {seed_stats['constructive_mean_hv']:.2f} -> {seed_stats['repaired_mean_hv']:.2f}; "
          f"repair {seed_stats['repair_mean_ms']:.1f} ms/child")
    print()

    runs: list[dict] = []
    for population in args.populations:
        print("=" * 78)
        print(f"Population {population}: {args.time_budget:g} s budget, seed 0")
        print("=" * 78)
        params = dict(DEFAULT_PARAMS)
        params.update(
            {
                "population": population,
                "generations": 100_000,
                "time_budget_s": args.time_budget,
                "stagnation_generations": None,
            }
        )
        result = solve(problem, params, seed=0)
        _print_result(f"population {population}", result)
        runs.append(
            {
                "section": "populations",
                "population": population,
                "seed": 0,
                "stop_reason": result.stop_reason,
                "generations": int(result.history[-1]["generation"]),
                "best_hv": result.best_cost.hard_violations,
                "best_hv_gen_0": int(result.history[0]["best_hv"]),
                "first_feasible_generation": next(
                    (int(row["generation"]) for row in result.history if float(row["best_hv"]) == 0.0),
                    None,
                ),
                "evaluations": result.evaluations,
                "runtime_s": result.runtime_s,
                "timing": result.extra["timing"],
            }
        )

    if not args.skip_scaled:
        print("=" * 78)
        print(f"Scaled dataset timing: {args.scaled_dataset}")
        print("=" * 78)
        scaled_dataset, _ = load_dataset(args.scaled_dataset)
        scaled_problem = build_problem(scaled_dataset)
        scaled_started = perf_counter()
        scaled_context = build_context(scaled_problem)
        scaled_context_ms = (perf_counter() - scaled_started) * 1000.0
        timing = _timing_diagnostic(scaled_problem, scaled_context, args.sweep_population, 0)
        timing["context_ms"] = scaled_context_ms
        print(f"  events                 : {len(scaled_problem.events)}")
        print(f"  build_context_ms       : {timing['context_ms']:.1f}")
        print(f"  constructive_ms        : {timing['constructive_ms']:.1f}")
        print(f"  evaluate_ms            : {timing['evaluate_ms']:.1f}")
        print(f"  one_generation_total_s : {_fmt(timing['one_generation_total_s'])}")
        print(f"  one_generation_hv      : {timing['one_generation_hv']}")
        print(f"  one_generation_phases  : {json.dumps({key: round(value, 2) for key, value in timing['one_generation_phases_s'].items()})}")
        print()
        runs.append({"section": "scaled", "dataset": args.scaled_dataset, **timing})

    print("=" * 78)
    print(f"repair_fraction sweep: population {args.sweep_population}, "
          f"{repair_budget:g} s budget, seeds {args.seeds}")
    print("=" * 78)
    sweep_rows: list[dict] = []
    for fraction in args.repair_fractions:
        per_seed: list[dict] = []
        for seed in args.seeds:
            params = dict(DEFAULT_PARAMS)
            params.update(
                {
                    "population": args.sweep_population,
                    "generations": 100_000,
                    "time_budget_s": repair_budget,
                    "stagnation_generations": None,
                    "repair_fraction": fraction,
                }
            )
            result = solve(problem, params, seed=seed)
            row = {
                "repair_fraction": fraction,
                "seed": seed,
                "stop_reason": result.stop_reason,
                "generations": int(result.history[-1]["generation"]),
                "best_hv": result.best_cost.hard_violations,
                "first_feasible_generation": next(
                    (int(r["generation"]) for r in result.history if float(r["best_hv"]) == 0.0),
                    None,
                ),
                "evaluations": result.evaluations,
                "runtime_s": result.runtime_s,
                "best_cost": result.best_cost.total,
                "repairs_attempted": result.extra["operator_stats"]["repairs_attempted"],
                "repairs_succeeded": result.extra["operator_stats"]["repairs_succeeded"],
            }
            per_seed.append(row)
            sweep_rows.append(row)
            print(f"  fraction={fraction:.2f} seed={seed}: stop={result.stop_reason} "
                  f"gens={row['generations']} hv={row['best_hv']} "
                  f"first={row['first_feasible_generation']} evals={row['evaluations']}")
        feasible = sum(1 for row in per_seed if row["best_hv"] == 0)
        print(f"  => fraction={fraction:.2f}: feasible {feasible}/{len(per_seed)}, "
              f"mean best_hv {np.mean([row['best_hv'] for row in per_seed]):.2f}, "
              f"mean gens {np.mean([row['generations'] for row in per_seed]):.1f}")
        print()

    feasibility_rows: list[dict] = []
    if args.feasibility_seeds > 0:
        print("=" * 78)
        print(f"10-seed feasibility: population {args.sweep_population}, "
              f"{feasibility_budget:g} s budget")
        print("=" * 78)
        for seed in range(args.feasibility_seeds):
            params = dict(DEFAULT_PARAMS)
            params.update(
                {
                    "population": args.sweep_population,
                    "generations": 100_000,
                    "time_budget_s": feasibility_budget,
                    "stagnation_generations": None,
                }
            )
            result = solve(problem, params, seed=seed)
            row = {
                "seed": seed,
                "stop_reason": result.stop_reason,
                "generations": int(result.history[-1]["generation"]),
                "best_hv": result.best_cost.hard_violations,
                "best_cost": result.best_cost.total,
                "first_feasible_generation": next(
                    (int(r["generation"]) for r in result.history if float(r["best_hv"]) == 0.0),
                    None,
                ),
                "evaluations": result.evaluations,
                "runtime_s": result.runtime_s,
            }
            feasibility_rows.append(row)
            print(f"  seed={seed}: feasible={result.feasible} hv={row['best_hv']} "
                  f"gens={row['generations']} first={row['first_feasible_generation']} "
                  f"cost={row['best_cost']:.2f}")
        feasible = sum(1 for row in feasibility_rows if row["best_hv"] == 0)
        print(f"  => feasible {feasible}/{len(feasibility_rows)}; "
              f"worst HV {max(row['best_hv'] for row in feasibility_rows)}; "
              f"mean best cost {np.mean([row['best_cost'] for row in feasibility_rows]):.2f}")
        print()

    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    print(f"  constructive+repair at generation 0 reaches HV 0 for "
          f"{seed_stats['repaired_feasible']}/{seed_stats['population']} seeded individuals.")
    print(f"  GA (population {args.populations[0]}) best HV after generation 0: "
          f"{int(runs[0]['best_hv_gen_0']) if runs else 'n/a'}.")
    if runs and runs[0].get("first_feasible_generation") is not None:
        print(f"  GA first reached HV 0 at generation {runs[0]['first_feasible_generation']}.")
    else:
        print("  GA did not reach HV 0 within the first profiling run.")
    print()

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "time_budget_s": args.time_budget,
                    "constructive": seed_stats,
                    "population_runs": runs,
                    "repair_fraction_sweep": sweep_rows,
                    "feasibility": feasibility_rows,
                },
                indent=2,
            )
        )
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
