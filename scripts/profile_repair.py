#!/usr/bin/env python3
"""Manual Spec 5 repair profiling harness.

Wall-clock measurements belong here rather than in pytest.  Run it on an idle
machine and copy the output into ``docs/decisions.md``.

    python scripts/profile_repair.py

The script loads the base dataset, builds a feasible baseline with the Spec 2
feasibility witness, runs 20 seeded random repairs (10 teacher-removal and 10
room-closure scenarios) and then compares repair with warm/cold full re-solves
on the first few scenarios at a stated reduced evaluation budget.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timetabler.data import load_dataset
from timetabler.model import build_problem
from timetabler.repair import full_resolve, random_disruption, repair
from tests.helpers import feasibility_witness


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    repaired = [row for row in rows if row["status"] == "repaired"]
    runtime = [row["runtime"] for row in rows]
    moved = [row["moved"] for row in rows]
    fraction = [row["fraction"] for row in rows]
    delta_soft = [row["delta_soft"] for row in rows if row["delta_soft"] is not None]
    levels = {level: sum(row["level"] == level for row in rows) for level in (0, 1, 2, 3)}
    return {
        "n": len(rows),
        "success": len(repaired),
        "median_moved": statistics.median(moved) if moved else 0,
        "mean_moved": statistics.fmean(moved) if moved else 0.0,
        "median_fraction": statistics.median(fraction) if fraction else 0.0,
        "median_delta_soft": statistics.median(delta_soft) if delta_soft else None,
        "median_runtime": statistics.median(runtime) if runtime else 0.0,
        "mean_runtime": statistics.fmean(runtime) if runtime else 0.0,
        "levels": levels,
    }


def _print_summary(label: str, summary: dict[str, Any]) -> None:
    levels = ", ".join(f"L{level}={count}" for level, count in summary["levels"].items())
    print(
        f"{label:<10} n={summary['n']:>2}  success={summary['success']:>2}/{summary['n']:<2}  "
        f"moved median/mean={summary['median_moved']:.1f}/{summary['mean_moved']:.2f}  "
        f"fraction={summary['median_fraction']:.3f}  "
        f"delta_soft={_fmt(summary['median_delta_soft'])}  "
        f"runtime med/mean={summary['median_runtime']:.3f}/{summary['mean_runtime']:.3f}s  "
        f"{levels}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/base")
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--resolve-count", type=int, default=5)
    parser.add_argument(
        "--resolve-evaluations",
        type=int,
        default=5000,
        help="reduced whole-problem budget for each full_resolve run",
    )
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    dataset, report = load_dataset(args.dataset)
    if dataset is None:
        raise SystemExit(f"dataset failed validation: {args.dataset}\n{report}")
    problem = build_problem(dataset)
    witness = feasibility_witness(problem, seed=2026, time_limit_seconds=60.0)
    if witness.solution is None or witness.hard_violations != 0:
        raise SystemExit("could not build a feasible base solution")
    baseline = witness.solution
    print(
        f"dataset={args.dataset} events={len(problem.events)} "
        f"baseline_hv={witness.hard_violations} witness={witness.elapsed_seconds:.2f}s "
        f"seed={args.seed}"
    )

    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, Any]] = []
    scenarios = []
    for index in range(args.scenarios):
        kind = "teacher_unavailable" if index % 2 == 0 else "room_closed"
        scope = "slots" if index % 5 == 4 else "day"
        disruption = random_disruption(problem, baseline, rng, kind=kind, scope=scope)
        scenarios.append((kind, scope, disruption))
        result = repair(problem, baseline, disruption, seed=index)
        row = {
            "index": index,
            "kind": kind,
            "scope": scope,
            "status": result.status,
            "moved": result.moved_count,
            "fraction": result.moved_fraction,
            "delta_soft": result.delta_soft,
            "runtime": result.runtime_s,
            "level": result.level_reached,
            "hv": (
                result.cost_after.hard_violations
                if result.cost_after is not None
                else None
            ),
            "repair_cost": result.repair_cost,
        }
        rows.append(row)
        print(
            f"repair {index:>2}: {kind:<20} {scope:<5} {result.status:<9} "
            f"moved={result.moved_count:<3} fraction={result.moved_fraction:.3f} "
            f"delta_soft={_fmt(result.delta_soft):>8} "
            f"hv={row['hv']} level={result.level_reached} runtime={result.runtime_s:.3f}s"
        )

    print("\nrepair aggregate")
    _print_summary("teacher", _summary([r for r in rows if r["kind"] == "teacher_unavailable"]))
    _print_summary("room", _summary([r for r in rows if r["kind"] == "room_closed"]))
    _print_summary("overall", _summary(rows))

    count = min(args.resolve_count, len(scenarios))
    if count:
        print(
            f"\nfull re-solve comparison (first {count}, SA, reduced "
            f"max_evaluations={args.resolve_evaluations}, time_budget_s=15)"
        )
        print(
            "idx  kind                 repair_moved  warm_moved  cold_moved  "
            "repair_soft  warm_soft  cold_soft  repair_s  warm_s  cold_s"
        )
        for index in range(count):
            kind, scope, disruption = scenarios[index]
            repair_row = rows[index]
            warm = full_resolve(
                problem,
                baseline,
                disruption,
                algorithm="sa",
                params={
                    "max_evaluations": args.resolve_evaluations,
                    "time_budget_s": 15.0,
                },
                seed=index,
                warm_start=True,
            )
            cold = full_resolve(
                problem,
                baseline,
                disruption,
                algorithm="sa",
                params={
                    "max_evaluations": args.resolve_evaluations,
                    "time_budget_s": 15.0,
                },
                seed=index,
                warm_start=False,
            )
            print(
                f"{index:>3}  {kind:<20} "
                f"{repair_row['moved']:>12}  {warm.moved_count:>10}  {cold.moved_count:>10}  "
                f"{_fmt(repair_row['delta_soft']):>11}  {_fmt(warm.delta_soft):>9}  "
                f"{_fmt(cold.delta_soft):>9}  {repair_row['runtime']:>8.3f}  "
                f"{warm.runtime_s:>6.3f}  {cold.runtime_s:>6.3f}"
            )
            print(
                f"     status warm/cold: {warm.status}/{cold.status}, "
                f"hv {warm.cost_after.hard_violations if warm.cost_after else 'n/a'}/"
                f"{cold.cost_after.hard_violations if cold.cost_after else 'n/a'}, "
                f"strategy {warm.stats['strategy']}/{cold.stats['strategy']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
