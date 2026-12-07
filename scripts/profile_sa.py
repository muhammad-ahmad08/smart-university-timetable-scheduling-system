#!/usr/bin/env python3
"""Manual profiling harness for the Spec 4 SA solver.

Deliberately not a pytest test: wall-clock measurements make CI flaky.  Run it
on an idle machine after any performance change and record the output in
``docs/decisions.md``.

    python scripts/profile_sa.py --time-budget 60 --seeds 10

Single-process sections measure throughput, the time split, the acceptance
trajectory, calibration and the 60 s evaluation count.  The 10-seed feasibility
check uses parallel processes (one dataset load per worker), which is safe
because each run is independent.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timetabler.constraints import conflict_events
from timetabler.data import load_dataset
from timetabler.model import Problem, build_problem
from timetabler.solvers.common import EvalCounter
from timetabler.solvers.constructive import constructive_solution
from timetabler.solvers.sa import DEFAULT_PARAMS, solve
from timetabler.solvers.sa_moves import MoveSelector
from timetabler.solvers.sa_schedule import calibrate_t0

GA_REFERENCE_SOFT_COST = 11.07
DATASETS = ("data/base", "data/scaled_50", "data/scaled_150")
TIMING_KEYS = ("proposal", "delta", "apply", "conflict_refresh", "bookkeeping")


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _load_problem(path: str) -> Problem:
    dataset, report = load_dataset(path)
    if dataset is None:
        raise SystemExit(f"dataset failed validation: {path}\n{report}")
    return build_problem(dataset)


def _with_hard_weight(problem: Problem, hard_weight: float) -> Problem:
    """Return a config copy with a different hard penalty (experiment only)."""

    return replace(
        problem, config=problem.config.model_copy(update={"hard_weight": float(hard_weight)})
    )


def _calibration_report(path: str) -> dict[str, Any]:
    problem = _load_problem(path)
    solution = constructive_solution(problem, 0)
    selector = MoveSelector(
        problem,
        DEFAULT_PARAMS["move_mix"],
        DEFAULT_PARAMS["conflict_bias_q"],
        DEFAULT_PARAMS["proposal_attempts"],
    )
    conflicts = conflict_events(problem, solution)
    counter = EvalCounter()
    started = perf_counter()
    calibration = calibrate_t0(
        problem,
        solution,
        np.random.default_rng(0),
        counter,
        n_moves=500,
        target_accept=0.8,
        move_sampler=lambda rng: selector.propose(problem, solution, conflicts, rng),
    )
    return {
        "dataset": path,
        "events": len(problem.events),
        "t0": calibration.t0,
        "achieved_accept": calibration.achieved_accept,
        "n_sampled": calibration.n_sampled,
        "n_worsening_used": calibration.n_worsening_used,
        "mean_worsening_delta": calibration.mean_worsening_delta,
        "fallback": calibration.fallback,
        "seconds": perf_counter() - started,
        "evaluations": counter.total,
    }


def _run_payload(payload: tuple[str, int, float | None, float | None]) -> dict[str, Any]:
    """Run one time-budgeted seed; top-level so ProcessPoolExecutor can pickle it."""

    path, seed, time_budget, hard_weight = payload
    problem = _load_problem(path)
    if hard_weight is not None:
        problem = _with_hard_weight(problem, hard_weight)
    started = perf_counter()
    if time_budget is None:
        result = solve(problem, {"max_evaluations": DEFAULT_PARAMS["max_evaluations"]}, seed=seed)
    else:
        result = solve(problem, {"max_evaluations": None, "time_budget_s": time_budget}, seed=seed)
    runtime = perf_counter() - started
    hard = float(problem.config.hard_weight)
    hv = int(result.best_cost.hard_violations)
    soft = float(result.best_cost.total - hard * hv)
    acceptance = result.extra.get("acceptance", {})
    return {
        "dataset": path,
        "seed": seed,
        "hard_weight": hard,
        "stop_reason": result.stop_reason,
        "feasible": bool(result.feasible),
        "hv": hv,
        "soft": soft,
        "runtime_s": runtime,
        "evaluations": int(result.evaluations),
        "delta_evaluations": int(result.delta_evaluations),
        "iterations_per_s": result.delta_evaluations / max(runtime, 1e-9),
        "t0": float(result.extra["schedule"]["t0"]),
        "reheats": int(result.extra["schedule"]["reheats"]),
        "eval_time_ms": float(result.extra.get("eval_time_ms", 0.0)),
        "post_feasible_proposals": int(acceptance.get("post_feasible_proposals", 0)),
        "post_feasible_hard_increasing": int(acceptance.get("post_feasible_hard_increasing", 0)),
        "post_feasible_hard_increasing_rate": float(
            acceptance.get("post_feasible_hard_increasing_rate", 0.0)
        ),
        "post_feasible_other_acceptance_rate": float(
            acceptance.get("post_feasible_other_acceptance_rate", 0.0)
        ),
        "conflict_refresh_share": _timing_share(result.extra.get("timing", {})),
        "timing": result.extra.get("timing", {}),
        "history": result.history,
    }


def _timing_share(timing: dict[str, float]) -> float:
    total = sum(float(timing.get(key, 0.0)) for key in TIMING_KEYS)
    return float(timing.get("conflict_refresh", 0.0)) / total if total > 0.0 else 0.0


def _throughput_report(path: str, time_budget: float, seed: int) -> dict[str, Any]:
    row = _run_payload((path, seed, time_budget, None))
    timing = {key: float(row["timing"].get(key, 0.0)) for key in TIMING_KEYS}
    loop_total = sum(timing.values())
    print(f"--- throughput / time split: {path}, seed {seed}, {time_budget:.0f} s ---")
    print(f"  stop_reason            : {row['stop_reason']}")
    print(f"  evaluations            : {row['evaluations']} ({row['delta_evaluations']} delta)")
    print(f"  iterations/s           : {_fmt(row['iterations_per_s'], 1)}")
    print(f"  evals in {time_budget:.0f} s        : {row['evaluations']}")
    print(f"  final hv / soft cost   : {row['hv']} / {_fmt(row['soft'], 3)}")
    print(f"  eval_time_ms           : {_fmt(row['eval_time_ms'], 3)}")
    print("  time split (seconds / share of loop):")
    for key in TIMING_KEYS:
        share = timing[key] / loop_total if loop_total else 0.0
        print(f"    {key:<18}: {_fmt(timing[key], 4)}  {share * 100:5.1f}%")
    print(
        "  post-feasible          : "
        f"{row['post_feasible_hard_increasing']}/{row['post_feasible_proposals']} proposals add hv "
        f"({100.0 * row['post_feasible_hard_increasing'] / max(1, row['post_feasible_proposals']):.1f}%), "
        f"their acceptance {100.0 * row['post_feasible_hard_increasing_rate']:.1f}%, "
        f"other acceptance {100.0 * row['post_feasible_other_acceptance_rate']:.1f}%"
    )
    print("  acceptance trajectory (iteration, temperature, acceptance_rate, best_cost, best_hv):")
    history = row["history"]
    if history:
        indices = sorted(
            {int(round(i * (len(history) - 1) / 11)) for i in range(12)}
        )
        for index in indices:
            item = history[index]
            print(
                f"    {int(item['iteration']):>7}  T={item['temperature']:.5f}  "
                f"acc={item['acceptance_rate']:.3f}  cost={item['best_cost']:.3f}  "
                f"hv={int(item['best_hv'])}"
            )
    print(
        "  decision: conflict refresh share "
        f"{100.0 * row['conflict_refresh_share']:.1f}% "
        f"({'switch to conflict_event_indices' if row['conflict_refresh_share'] > 0.15 else 'keep conflict_events'})"
    )
    return row


def _summary(rows: list[dict[str, Any]]) -> None:
    feasible = [row for row in rows if row["feasible"]]
    evaluations = sorted(row["evaluations"] for row in rows)
    print("--- feasibility (parallel workers) ---")
    print(f"  feasible seeds         : {len(feasible)}/{len(rows)}")
    print(f"  best HV values         : {[row['hv'] for row in rows]}")
    print(f"  soft costs             : {[_fmt(row['soft'], 3) for row in rows]}")
    if feasible:
        mean_soft = statistics.mean(row["soft"] for row in feasible)
        print(f"  mean soft (feasible)   : {_fmt(mean_soft, 3)}")
        print(f"  GA reference (60 s)    : {_fmt(GA_REFERENCE_SOFT_COST, 3)}")
    print(f"  mean iterations/s      : {_fmt(statistics.mean(row['iterations_per_s'] for row in rows), 1)}")
    print(f"  mean eval_time_ms      : {_fmt(statistics.mean(row['eval_time_ms'] for row in rows), 3)}")
    print(f"  mean evaluations       : {_fmt(statistics.mean(evaluations), 1)}")
    print(f"  median evaluations     : {_fmt(statistics.median(evaluations), 1)}")
    print(
        "  soft mean/min/max      : "
        f"{_fmt(statistics.mean(row['soft'] for row in rows), 3)} / "
        f"{_fmt(min(row['soft'] for row in rows), 3)} / {_fmt(max(row['soft'] for row in rows), 3)} "
        f"(GA 60 s: {_fmt(GA_REFERENCE_SOFT_COST, 3)})"
    )
    print(f"  mean T0                : {_fmt(statistics.mean(row['t0'] for row in rows), 4)}")
    print(f"  mean reheats           : {_fmt(statistics.mean(row['reheats'] for row in rows), 2)}")


def _recommended_budget(evaluations: list[float]) -> tuple[float, int]:
    median = statistics.median(evaluations)
    return median, int(median // 5000) * 5000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-budget", type=float, default=60.0)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--throughput-seed", type=int, default=0)
    parser.add_argument(
        "--budget-seeds",
        type=int,
        default=3,
        help="single-process 60 s runs used for the B7 median evaluation count",
    )
    parser.add_argument("--dataset", default="data/base")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--no-reduced-hard-weight",
        action="store_true",
        help="skip the 3-seed reduced-hard-weight experiment even if SA misses a target",
    )
    parser.add_argument(
        "--skip-feasibility",
        action="store_true",
        help="only measure throughput/B7; do not launch feasibility worker processes",
    )
    parser.add_argument(
        "--feasibility-only",
        action="store_true",
        help="run only the parallel seed check using DEFAULT_PARAMS[max_evaluations]",
    )
    args = parser.parse_args()

    payload: dict[str, Any] = {"time_budget": args.time_budget, "seeds": args.seeds}
    if args.feasibility_only:
        print(
            f"--- final-default feasibility ({args.seeds} seeds, "
            f"max_evaluations={DEFAULT_PARAMS['max_evaluations']}) ---"
        )
        payloads = [(args.dataset, seed, None, None) for seed in range(args.seeds)]
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            rows = list(pool.map(_run_payload, payloads))
        _summary(rows)
        payload["feasibility"] = [{k: v for k, v in row.items() if k != "history"} for row in rows]
        feasible_count = sum(1 for row in rows if row["feasible"])
        feasible_rows = [row for row in rows if row["feasible"]]
        mean_soft = statistics.mean(row["soft"] for row in feasible_rows) if feasible_rows else float("inf")
        if feasible_count < 9 or mean_soft > GA_REFERENCE_SOFT_COST:
            reduced_hard_weight = 100.0
            print(f"--- reduced hard_weight smoke-free experiment ({reduced_hard_weight:g}), 3 seeds ---")
            reduced_payloads = [
                (args.dataset, seed, args.time_budget, reduced_hard_weight) for seed in range(3)
            ]
            with ProcessPoolExecutor(max_workers=max(1, min(3, args.jobs))) as pool:
                reduced_rows = list(pool.map(_run_payload, reduced_payloads))
            for row in reduced_rows:
                print(
                    f"  seed {row['seed']}: feasible={row['feasible']} hv={row['hv']} "
                    f"soft={_fmt(row['soft'], 3)} evals={row['evaluations']}"
                )
            payload["reduced_hard_weight"] = {
                "hard_weight": reduced_hard_weight,
                "rows": [{k: v for k, v in row.items() if k != "history"} for row in reduced_rows],
            }
        else:
            print("  feasibility/quality targets met; no reduced-hard-weight experiment needed.")
        if args.json is not None:
            args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"raw JSON written to {args.json}")
        return

    print("=== SA calibration on all datasets ===")
    calibrations = []
    for path in DATASETS:
        calibration = _calibration_report(path)
        calibrations.append(calibration)
        print(
            f"  {path:<18} events={calibration['events']:>4}  "
            f"T0={calibration['t0']:.4f}  accept={calibration['achieved_accept']:.4f}  "
            f"used={calibration['n_worsening_used']}/{calibration['n_sampled']}  "
            f"fallback={calibration['fallback']}"
        )
    payload["calibration"] = calibrations

    throughput = _throughput_report(args.dataset, args.time_budget, args.throughput_seed)
    payload["throughput"] = {k: v for k, v in throughput.items() if k != "history"}

    print()
    print(f"--- single-process budget measurement ({max(1, args.budget_seeds)} x {args.time_budget:.0f} s) ---")
    budget_rows = [throughput]
    for seed in range(1, max(1, args.budget_seeds)):
        row = _run_payload((args.dataset, seed, args.time_budget, None))
        budget_rows.append(row)
        print(f"  seed {seed}: evaluations={row['evaluations']} soft={_fmt(row['soft'], 3)}")
    budget_evaluations = [float(row["evaluations"]) for row in budget_rows]
    median_evaluations, recommended = _recommended_budget(budget_evaluations)
    payload["budget"] = {
        "evaluations": budget_evaluations,
        "median": median_evaluations,
        "recommended_max_evaluations": recommended,
    }
    print(f"  per-seed evaluations   : {[int(value) for value in budget_evaluations]}")
    print(f"  median                 : {_fmt(median_evaluations, 1)}")
    print(f"  B7 recommended default : max_evaluations = {recommended} (median rounded down to 5,000)")

    if not args.skip_feasibility:
        rows: list[dict[str, Any]] = []
        # The final feasibility check uses the measured B7 default as an exact
        # evaluation cap, not a second wall-clock-driven run.
        payloads = [(args.dataset, seed, None, None) for seed in range(args.seeds)]
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            for row in pool.map(_run_payload, payloads):
                rows.append(row)
        _summary(rows)
        payload["feasibility"] = [{k: v for k, v in row.items() if k != "history"} for row in rows]

        feasible_count = sum(1 for row in rows if row["feasible"])
        feasible_rows = [row for row in rows if row["feasible"]]
        mean_soft = statistics.mean(row["soft"] for row in feasible_rows) if feasible_rows else float("inf")
        needs_experiment = feasible_count < 9 or mean_soft > GA_REFERENCE_SOFT_COST
        if needs_experiment and not args.no_reduced_hard_weight:
            reduced_hard_weight = 100.0
            print()
            print(f"=== reduced hard_weight experiment ({reduced_hard_weight:g}), 3 seeds x {args.time_budget:.0f} s ===")
            reduced_rows: list[dict[str, Any]] = []
            reduced_payloads = [
                (args.dataset, seed, args.time_budget, reduced_hard_weight) for seed in range(3)
            ]
            with ProcessPoolExecutor(max_workers=max(1, min(3, args.jobs))) as pool:
                for row in pool.map(_run_payload, reduced_payloads):
                    reduced_rows.append(row)
            for row in reduced_rows:
                print(
                    f"  seed {row['seed']}: feasible={row['feasible']} hv={row['hv']} "
                    f"soft={_fmt(row['soft'], 3)} evals={row['evaluations']}"
                )
            feasible_reduced = [row for row in reduced_rows if row["feasible"]]
            if feasible_reduced:
                print(
                    f"  mean soft (feasible)   : "
                    f"{_fmt(statistics.mean(row['soft'] for row in feasible_reduced), 3)}"
                )
            payload["reduced_hard_weight"] = {
                "hard_weight": reduced_hard_weight,
                "rows": [{k: v for k, v in row.items() if k != "history"} for row in reduced_rows],
            }
        elif not needs_experiment:
            print("  feasibility/quality targets met; no reduced-hard-weight experiment needed.")

    if args.json is not None:
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nraw JSON written to {args.json}")


if __name__ == "__main__":
    main()
