"""Code that executes inside a fresh experiment worker process.

Workers only read datasets and write per-run registry records; they never touch
the shared CSV files.  The parent process is the single writer.
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from timetabler.data import load_dataset
from timetabler.experiments import manifest
from timetabler.experiments import registry
from timetabler.experiments.datasets import dataset as load_dataset_by_id
from timetabler.experiments.results import repair_row_from_result, row_from_result
from timetabler.experiments.suites import (
    RESOLVE_EVALS,
    RunSpec,
    ScenarioSpec,
    budget_params,
)
from timetabler.constraints import PROFILES, reweight
from timetabler.model import Problem, build_problem
from timetabler.repair import full_resolve, random_disruption, repair
from timetabler.solvers import sa_resolve_params, solve as solve_ga, solve_sa


def _task_failure(run_id: str, task: str, exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "run_id": run_id,
        "task": task,
        "exception": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
    }


def _problem_for_record(record: registry.RunRecord, runs_dir: Path) -> Problem:
    snapshot = Path(runs_dir) / "datasets" / record.dataset_fingerprint
    dataset, report = load_dataset(snapshot)
    if dataset is None:
        raise RuntimeError(
            f"snapshot for run {record.run_id!r} did not load: "
            f"{report.error_count} error(s)"
        )
    return build_problem(dataset)


def run_solve_task(spec: RunSpec, results_dir: str | Path) -> dict[str, Any]:
    """Run one GA/SA task, persist its record and return its results row."""

    results_path = Path(results_dir)
    try:
        current = load_dataset_by_id(spec.dataset_id)
        problem = build_problem(current)
        weights = dict(PROFILES[spec.weights_profile])
        for key, multiplier in spec.weight_multipliers.items():
            weights[key] = weights.get(key, 0.0) * float(multiplier)
        if spec.weight_multipliers:
            problem = reweight(problem, weights)
        params = {**budget_params(spec.algorithm, spec.budget), **spec.params_overrides}
        if spec.algorithm == "ga":
            result = solve_ga(problem, params, spec.seed)
        else:
            result = solve_sa(problem, params, spec.seed)
        code_hash = manifest.solver_code_hash()
        record = registry.save_run(
            problem,
            result,
            source="experiment",
            dataset_id=spec.dataset_id,
            weights_profile=spec.weights_profile,
            runs_dir=results_path / "runs",
            run_id=spec.run_id,
            extra={
                "experiment": spec.experiment,
                "config_key": spec.config_key,
                "budget_mode": spec.budget.mode,
                "suite": spec.experiment,
                "stress": spec.stress,
            },
        )
        row = row_from_result(spec, result, solver_code_hash=code_hash, verified=result.feasible)
        row["run_id"] = record.run_id
        return {"ok": True, "run_id": spec.run_id, "task": "solve", "row": row, "pid": os.getpid()}
    except BaseException as exc:  # noqa: BLE001 - the parent records the failure
        return _task_failure(spec.run_id, "solve", exc)


def run_repair_task(
    scenario: ScenarioSpec,
    results_dir: str | Path,
    *,
    dataset_id: str = "base",
    baseline_run_id: str,
    resolve_evals: int = RESOLVE_EVALS,
) -> dict[str, Any]:
    """Run the three E9 strategies for one disruption scenario."""

    results_path = Path(results_dir)
    runs_dir = results_path / "runs"
    task_id = scenario.task_id
    try:
        import json

        record_path = runs_dir / f"{baseline_run_id}.json"
        if not record_path.is_file():
            raise RuntimeError(
                f"E9 baseline {baseline_run_id!r} is missing; run the E1 baseline first"
            )
        record = registry.RunRecord(**json.loads(record_path.read_text(encoding="utf-8")))
        if int(record.metrics.get("hard_violations", 1)) != 0:
            raise RuntimeError(
                f"E9 baseline {baseline_run_id!r} is infeasible "
                f"(HV={record.metrics.get('hard_violations')}); stop and report"
            )
        problem = _problem_for_record(record, runs_dir)
        _, baseline = registry.load_run(baseline_run_id, problem, runs_dir)

        rng = np.random.default_rng(scenario.scenario_seed)
        disruption = random_disruption(problem, baseline, rng, kind=scenario.kind)

        result = repair(problem, baseline, disruption, seed=scenario.scenario_seed)
        repair_id = scenario.strategy_run_id("repair")
        registry.save_repair_run(
            problem,
            result,
            algorithm="repair",
            dataset_id=dataset_id,
            weights_profile="balanced",
            source="experiment",
            runs_dir=runs_dir,
            run_id=repair_id,
            extra={"experiment": "e9", "scenario": scenario.scenario, "strategy": "repair"},
        )
        rows = [
            repair_row_from_result(scenario, "repair", result, problem=problem, run_id=repair_id)
        ]

        solver_params = sa_resolve_params(
            {
                "max_evaluations": int(resolve_evals),
                "time_budget_s": 300.0,
                "max_iterations": None,
                "stagnation_steps": None,
            }
        )
        for strategy, warm in (
            ("full_resolve_warm", True),
            ("full_resolve_cold", False),
        ):
            solved = full_resolve(
                problem,
                baseline,
                disruption,
                algorithm="sa",
                params=solver_params,
                seed=scenario.scenario_seed,
                warm_start=warm,
            )
            strategy_id = scenario.strategy_run_id(strategy)
            registry.save_repair_run(
                problem,
                solved,
                algorithm="sa",
                dataset_id=dataset_id,
                weights_profile="balanced",
                source="experiment",
                runs_dir=runs_dir,
                run_id=strategy_id,
                extra={"experiment": "e9", "scenario": scenario.scenario, "strategy": strategy},
            )
            rows.append(
                repair_row_from_result(
                    scenario, strategy, solved, problem=problem, run_id=strategy_id
                )
            )
        return {"ok": True, "run_id": task_id, "task": "repair", "rows": rows, "pid": os.getpid()}
    except BaseException as exc:  # noqa: BLE001 - the parent records the failure
        return _task_failure(task_id, "repair", exc)


__all__ = ["run_repair_task", "run_solve_task"]
