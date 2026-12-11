"""Code that executes inside a fresh experiment worker process.

Workers only read datasets and write per-run registry records; they never touch
the shared CSV files.  The parent process is the single writer.
"""

from __future__ import annotations

import os
import json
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
from timetabler.repair import DEFAULT_PARAMS as REPAIR_DEFAULT_PARAMS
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


def _persist_repair_outcome(
    scenario: ScenarioSpec,
    strategy: str,
    result: Any,
    problem: Problem,
    runs_dir: Path,
    run_id: str,
    dataset_id: str,
) -> dict[str, Any]:
    """Save a repair outcome, using a verifiable sidecar for impossible runs."""

    row = repair_row_from_result(
        scenario, strategy, result, problem=problem, run_id=run_id
    )
    if result.status != "impossible" and result.solution is not None:
        registry.save_repair_run(
            problem,
            result,
            algorithm="repair" if strategy == "repair" else "sa",
            dataset_id=dataset_id,
            weights_profile="balanced",
            source="experiment",
            runs_dir=runs_dir,
            run_id=run_id,
            extra={"experiment": "e9", "scenario": scenario.scenario, "strategy": strategy},
        )
        return row

    if result.status != "impossible" or result.solution is not None:
        raise RuntimeError(
            f"repair outcome {run_id!r} has status={result.status!r} but no consistent solution state"
        )

    issues = [issue.model_dump(mode="json") for issue in result.issues]
    unplaceable = [
        {"event_id": item.event_id, "reason": item.reason}
        for item in result.unplaceable
    ]
    reason_codes = sorted({str(issue.get("code", "UNKNOWN")) for issue in issues})
    row.update(
        {
            "status": "impossible",
            "feasible": False,
            "moved_count": "",
            "moved_fraction": "",
            "perturbation": "",
            "soft_after": "",
            "delta_soft": "",
            "repair_cost": "",
        }
    )
    agreement_fields = (
        "run_id", "scenario", "strategy", "status", "feasible", "runtime_s", "evaluations"
    )
    sidecar = {
        "run_id": run_id,
        "status": "impossible",
        "reason_codes": reason_codes,
        "issues": issues,
        "unplaceable": unplaceable,
        "row": {field: row[field] for field in agreement_fields},
        "git_commit": manifest.git_info().get("git_commit"),
        "solver_code_hash": manifest.solver_code_hash(),
    }
    path = runs_dir / f"{run_id}.impossible.json"
    path.write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    return row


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
        rows = [
            _persist_repair_outcome(
                scenario, "repair", result, problem, runs_dir, repair_id, dataset_id
            )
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
            resolve_params = solver_params
            if result.status == "impossible":
                # The impossible branch in full_resolve builds its diagnostic
                # RepairResult using this repair-context setting before solver
                # params are consumed. Supply it here to avoid the missing-key
                # failure in that branch; no solver runs for an impossible case.
                resolve_params = {
                    **solver_params,
                    "neighbourhood_days": REPAIR_DEFAULT_PARAMS["neighbourhood_days"],
                }
            solved = full_resolve(
                problem,
                baseline,
                disruption,
                algorithm="sa",
                params=resolve_params,
                seed=scenario.scenario_seed,
                warm_start=warm,
            )
            strategy_id = scenario.strategy_run_id(strategy)
            rows.append(
                _persist_repair_outcome(
                    scenario, strategy, solved, problem, runs_dir, strategy_id, dataset_id
                )
            )
        return {"ok": True, "run_id": task_id, "task": "repair", "rows": rows, "pid": os.getpid()}
    except BaseException as exc:  # noqa: BLE001 - the parent records the failure
        return _task_failure(task_id, "repair", exc)


__all__ = ["run_repair_task", "run_solve_task"]
