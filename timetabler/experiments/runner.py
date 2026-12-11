"""Stage scheduler and process pool for Spec 7 experiments."""

from __future__ import annotations

import multiprocessing as mp
import os
import json
import random
import sys
import time
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from . import manifest
from .datasets import dataset_ids as all_dataset_ids
from .results import (
    FAILURE_COLUMNS,
    append_failure,
    append_repair_result,
    append_result,
    load_failures,
    load_repair_results,
    load_results,
)
from .suites import (
    N_EVALS,
    RESOLVE_EVALS,
    T,
    T_SHORT,
    RunSpec,
    ScenarioSpec,
    e9_baseline_run_id,
    e9_scenarios,
    smoke_baseline_run_id,
    smoke_scenarios,
    smoke_specs,
    suite_specs,
)

TaskOutcome = dict[str, Any]
SolveTask = Callable[[RunSpec, str | Path], TaskOutcome]
RepairTask = Callable[..., TaskOutcome]


@dataclass
class RunSummary:
    """Outcome of one ``run_suite`` call."""

    suite: str
    results_dir: Path
    planned: int
    completed: int
    skipped: int
    failed: int
    elapsed_s: float
    dry_run: bool = False
    planned_by_experiment: dict[str, int] = field(default_factory=dict)
    estimated_sequential_s: float = 0.0
    worker_pids: set[int] = field(default_factory=set)
    planned_task_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "results_dir": str(self.results_dir),
            "planned": self.planned,
            "completed": self.completed,
            "skipped": self.skipped,
            "failed": self.failed,
            "elapsed_s": self.elapsed_s,
            "dry_run": self.dry_run,
            "planned_by_experiment": dict(self.planned_by_experiment),
            "estimated_sequential_s": self.estimated_sequential_s,
            "planned_task_ids": list(self.planned_task_ids),
        }


def _worker_init() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def _plan(
    suite: str,
    *,
    smoke: bool,
    seeds: Sequence[int] | None,
    budget_s: float,
    eval_budget: int,
    short_budget_s: float,
    stress_base_s: float,
    stress_scale_s: float,
) -> tuple[list[RunSpec], list[ScenarioSpec], str, str]:
    if smoke:
        specs = smoke_specs()
        scenarios = smoke_scenarios()
        baseline = smoke_baseline_run_id()
        dataset_id = "scaled_50"
    else:
        specs = suite_specs(
            suite,
            time_s=budget_s,
            short_time_s=short_budget_s,
            evals=eval_budget,
            base_time=stress_base_s,
            scale_time=stress_scale_s,
        )
        scenarios = e9_scenarios() if suite.lower() in {"all", "e9"} else []
        baseline = e9_baseline_run_id()
        dataset_id = "base"
    if seeds is not None:
        wanted = set(int(seed) for seed in seeds)
        specs = [spec for spec in specs if spec.seed in wanted]
        if not smoke:
            scenarios = [scenario for scenario in scenarios if scenario.scenario_seed in wanted]
    return specs, scenarios, baseline, dataset_id


def _estimated_seconds(spec: RunSpec) -> float:
    if spec.budget.mode == "time":
        return float(spec.budget.time_s or 0.0)
    evaluations = float(spec.budget.evals or 0)
    per_eval = 0.0021 if spec.algorithm == "ga" else 0.00077
    return evaluations * per_eval


def estimate_plan(specs: Sequence[RunSpec], scenarios: Sequence[ScenarioSpec], *, resolve_evals: int = RESOLVE_EVALS) -> dict[str, Any]:
    """Return per-experiment counts and a conservative sequential estimate."""

    counts: dict[str, int] = {}
    seconds = 0.0
    for spec in specs:
        counts[spec.experiment] = counts.get(spec.experiment, 0) + 1
        seconds += _estimated_seconds(spec)
    if scenarios:
        counts["e9"] = len(scenarios)
        seconds += len(scenarios) * (1.0 + 2.0 * resolve_evals * 0.0008)
    counts["total"] = sum(counts.values())
    return {"counts": counts, "sequential_s": seconds}


def _completed_solve(results_dir: Path) -> set[str]:
    frame = load_results(results_dir / "results.csv")
    if frame.empty:
        return set()
    return {
        str(run_id)
        for run_id in frame["run_id"].tolist()
        if (results_dir / "runs" / f"{run_id}.json").is_file()
    }


def _completed_scenarios(results_dir: Path, scenarios: Sequence[ScenarioSpec]) -> set[str]:
    frame = load_repair_results(results_dir / "repair_results.csv")
    existing = {str(run_id) for run_id in frame["run_id"].tolist()} if not frame.empty else set()
    done: set[str] = set()
    for scenario in scenarios:
        ids = [
            scenario.strategy_run_id(strategy)
            for strategy in ("repair", "full_resolve_warm", "full_resolve_cold")
        ]
        if all(run_id in existing for run_id in ids) and all(
            (results_dir / "runs" / f"{run_id}.json").is_file()
            or (results_dir / "runs" / f"{run_id}.impossible.json").is_file()
            for run_id in ids
        ):
            done.add(scenario.task_id)
    return done


def _failures(results_dir: Path) -> set[str]:
    frame = load_failures(results_dir / "failures.csv")
    return set(frame["run_id"].tolist()) if not frame.empty else set()


def _record_failure(results_dir: Path, outcome: TaskOutcome) -> None:
    append_failure(
        results_dir / "failures.csv",
        {
            "run_id": outcome.get("run_id", "unknown"),
            "task": outcome.get("task", "unknown"),
            "exception": outcome.get("exception", "unknown error"),
            "traceback": outcome.get("traceback", ""),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )


def _resolve_failure(results_dir: Path, run_id: str) -> None:
    """Move a previously failed task's audit row out of the active retry list."""

    failures_path = results_dir / "failures.csv"
    frame = load_failures(failures_path)
    if frame.empty:
        return
    resolved = frame[frame["run_id"].astype(str) == str(run_id)]
    if resolved.empty:
        return
    remaining = frame[frame["run_id"].astype(str) != str(run_id)]
    resolved_path = results_dir / "failures_resolved.csv"
    for row in resolved.to_dict("records"):
        append_failure(resolved_path, row)
    temp = failures_path.with_name(".failures.csv.tmp")
    remaining.reindex(columns=list(FAILURE_COLUMNS)).to_csv(temp, index=False)
    temp.replace(failures_path)


def _execute_solve(task: SolveTask, spec: RunSpec, results_dir: Path) -> TaskOutcome:
    try:
        return task(spec, results_dir)
    except BaseException as exc:  # noqa: BLE001 - failures become rows, not crashes
        import traceback

        return {
            "ok": False,
            "run_id": spec.run_id,
            "task": "solve",
            "exception": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _execute_repair(
    task: RepairTask,
    scenario: ScenarioSpec,
    results_dir: Path,
    dataset_id: str,
    baseline_run_id: str,
    resolve_evals: int,
) -> TaskOutcome:
    try:
        return task(
            scenario,
            results_dir,
            dataset_id=dataset_id,
            baseline_run_id=baseline_run_id,
            resolve_evals=resolve_evals,
        )
    except BaseException as exc:  # noqa: BLE001
        import traceback

        return {
            "ok": False,
            "run_id": scenario.task_id,
            "task": "repair",
            "exception": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _run_pool(
    tasks: list[tuple[Any, ...]],
    *,
    workers: int,
    execute: Callable[..., TaskOutcome],
    on_outcome: Callable[[TaskOutcome], None],
) -> set[int]:
    """Run tasks in fresh spawn processes; parent handles every outcome."""

    pids: set[int] = set()
    if not tasks:
        return pids
    context = mp.get_context("spawn")
    executor = ProcessPoolExecutor(
        max_workers=max(1, workers),
        mp_context=context,
        max_tasks_per_child=1,
        initializer=_worker_init,
    )
    try:
        future_map = {}
        for task in tasks:
            future = executor.submit(execute, *task)
            future_map[future] = task
        for future in as_completed(future_map):
            task = future_map[future]
            try:
                outcome = future.result()
            except BrokenProcessPool:
                raise
            if outcome.get("pid"):
                pids.add(int(outcome["pid"]))
            on_outcome(outcome)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return pids


def _write_pass_manifest(
    results_dir: Path,
    *,
    suite: str,
    workers: int,
    budget_s: float,
    eval_budget: int,
    seeds: Sequence[int],
    plan: dict[str, Any],
    dataset_ids: Sequence[str],
    command: str | None,
) -> None:
    calibration = None
    preflight_path = results_dir / "preflight.json"
    if preflight_path.is_file():
        try:
            calibration = json.loads(preflight_path.read_text(encoding="utf-8")).get("calibration")
        except (OSError, ValueError):
            calibration = None
    payload = manifest.build_manifest(
        workers=workers,
        budgets={
            "T": budget_s,
            "T_short": T_SHORT,
            "N": eval_budget,
            "resolve_evals": RESOLVE_EVALS,
        },
        seeds=seeds,
        suite=suite,
        dataset_ids=dataset_ids,
        run_counts=plan["counts"],
        calibration=calibration,
        command=command,
    )
    manifest.write_manifest(results_dir / "manifest.json", payload)


def run_suite(
    suite: str,
    *,
    workers: int | None,
    budget_s: float = T,
    eval_budget: int = N_EVALS,
    short_budget_s: float = T_SHORT,
    stress_base_s: float = 5.0,
    stress_scale_s: float = 10.0,
    seeds: Sequence[int] | None = None,
    results_dir: str | Path = "results",
    force: bool = False,
    allow_dirty: bool = False,
    smoke: bool = False,
    analyze: bool = True,
    retry_failed: bool = False,
    dry_run: bool = False,
    solve_task: SolveTask | None = None,
    repair_task: RepairTask | None = None,
    resolve_evals: int = RESOLVE_EVALS,
    command: str | None = None,
) -> RunSummary:
    """Execute (or dry-run) one experiment suite."""

    started = time.perf_counter()
    results_path = Path(results_dir)
    if smoke and results_path == Path("results"):
        results_path = Path("results_smoke")
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) // 2)
    workers = max(1, int(workers))

    solve_specs, scenarios, baseline_id, baseline_dataset = _plan(
        suite,
        smoke=smoke,
        seeds=seeds,
        budget_s=budget_s,
        eval_budget=eval_budget,
        short_budget_s=short_budget_s,
        stress_base_s=stress_base_s,
        stress_scale_s=stress_scale_s,
    )
    plan = estimate_plan(solve_specs, scenarios, resolve_evals=resolve_evals)
    if dry_run:
        return RunSummary(
            suite=suite,
            results_dir=results_path,
            planned=plan["counts"]["total"],
            completed=0,
            skipped=0,
            failed=0,
            elapsed_s=time.perf_counter() - started,
            dry_run=True,
            planned_by_experiment=plan["counts"],
            estimated_sequential_s=plan["sequential_s"],
            planned_task_ids=tuple([spec.run_id for spec in solve_specs] + [scenario.task_id for scenario in scenarios]),
        )

    if not allow_dirty and not smoke:
        dirty = manifest.git_info().get("git_dirty")
        if dirty:
            raise RuntimeError(
                "the working tree is dirty; commit/freeze the solver code or pass --allow-dirty"
            )

    if solve_task is None:
        from .worker import run_solve_task

        solve_task = run_solve_task
    if repair_task is None:
        from .worker import run_repair_task

        repair_task = run_repair_task

    results_path.mkdir(parents=True, exist_ok=True)
    dataset_scope = sorted({spec.dataset_id for spec in solve_specs} | {baseline_dataset})
    _write_pass_manifest(
        results_path,
        suite=suite,
        workers=workers,
        budget_s=budget_s,
        eval_budget=eval_budget,
        seeds=list(seeds) if seeds is not None else list(range(10)),
        plan=plan,
        dataset_ids=dataset_scope,
        command=command,
    )

    completed_ids = _completed_solve(results_path)
    completed_scenarios = _completed_scenarios(results_path, scenarios)
    failed_ids = _failures(results_path)
    if retry_failed:
        solve_specs = [spec for spec in solve_specs if spec.run_id in failed_ids]
        scenarios = [scenario for scenario in scenarios if scenario.task_id in failed_ids]

    if not force:
        solve_specs = [spec for spec in solve_specs if spec.run_id not in completed_ids]
        scenarios = [scenario for scenario in scenarios if scenario.task_id not in completed_scenarios]

    skipped = plan["counts"]["total"] - len(solve_specs) - len(scenarios)
    succeeded = 0
    failed = 0

    def handle(outcome: TaskOutcome) -> None:
        nonlocal succeeded, failed
        if not outcome.get("ok"):
            failed += 1
            _record_failure(results_path, outcome)
            print(f"[failed] {outcome.get('run_id')}: {outcome.get('exception')}", flush=True)
            return
        if outcome.get("task") == "repair":
            for row in outcome.get("rows", []):
                append_repair_result(results_path / "repair_results.csv", row)
            succeeded += 1
            _resolve_failure(results_path, str(outcome.get("run_id", "")))
            summary = outcome.get("rows", [{}])[0]
            print(
                f"[{succeeded + skipped}/{plan['counts']['total']}] e9 "
                f"{summary.get('scenario')} {summary.get('kind')} ok",
                flush=True,
            )
        else:
            append_result(results_path / "results.csv", outcome["row"])
            succeeded += 1
            _resolve_failure(results_path, str(outcome.get("run_id", "")))
            row = outcome["row"]
            print(
                f"[{succeeded + skipped}/{plan['counts']['total']}] "
                f"{row.get('experiment')} {row.get('algorithm')} {row.get('config_key')} "
                f"s{row.get('seed')} HV={row.get('hard_violations')} "
                f"soft={row.get('soft_total')} {row.get('runtime_s')}s",
                flush=True,
            )

    pids: set[int] = set()
    stage0 = [spec for spec in solve_specs if spec.stage == 0]
    stage1 = scenarios
    stage2 = [spec for spec in solve_specs if spec.stage == 2]

    shuffle = random.Random(12345)
    shuffle.shuffle(stage0)
    shuffle.shuffle(stage1)

    def solve_tasks(task_list: Sequence[RunSpec]) -> list[tuple[Any, ...]]:
        return [(solve_task, spec, results_path) for spec in task_list]

    def repair_tasks(task_list: Sequence[ScenarioSpec]) -> list[tuple[Any, ...]]:
        return [
            (
                repair_task,
                scenario,
                results_path,
                baseline_dataset,
                baseline_id,
                resolve_evals,
            )
            for scenario in task_list
        ]

    if stage0:
        pids |= _run_pool(
            solve_tasks(stage0),
            workers=workers,
            execute=_execute_solve,
            on_outcome=handle,
        )
    if stage1:
        pids |= _run_pool(
            repair_tasks(stage1),
            workers=workers,
            execute=_execute_repair,
            on_outcome=handle,
        )
    if stage2:
        pids |= _run_pool(
            solve_tasks(stage2),
            workers=1,
            execute=_execute_solve,
            on_outcome=handle,
        )

    _write_pass_manifest(
        results_path,
        suite=suite,
        workers=workers,
        budget_s=budget_s,
        eval_budget=eval_budget,
        seeds=list(seeds) if seeds is not None else list(range(10)),
        plan=plan,
        dataset_ids=dataset_scope,
        command=command,
    )

    if analyze:
        from .analysis.pipeline import analyze_results

        analyze_results(results_path)

    return RunSummary(
        suite=suite,
        results_dir=results_path,
        planned=plan["counts"]["total"],
        completed=succeeded,
        skipped=max(0, skipped),
        failed=failed,
        elapsed_s=time.perf_counter() - started,
        planned_by_experiment=plan["counts"],
        estimated_sequential_s=plan["sequential_s"],
        worker_pids=pids,
    )


def print_dry_run(summary: RunSummary) -> None:
    """Print the plan in the form used by ``--dry-run`` and tests."""

    print(f"suite: {summary.suite}")
    for experiment, count in sorted(summary.planned_by_experiment.items()):
        if experiment == "total":
            continue
        print(f"  {experiment}: {count} task(s)")
    print(f"  total: {summary.planned} task(s)")
    print(f"  estimated sequential duration: {summary.estimated_sequential_s / 60.0:.1f} min")


__all__ = [
    "RunSummary",
    "estimate_plan",
    "print_dry_run",
    "run_suite",
]
