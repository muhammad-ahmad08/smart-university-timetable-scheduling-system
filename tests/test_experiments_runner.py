"""Spec 7 runner tests using fast, picklable fake task functions."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from pathlib import Path

import pytest

from timetabler.experiments import manifest, runner
from timetabler.experiments.results import (
    REPAIR_COLUMNS,
    RESULT_COLUMNS,
    append_repair_result,
    load_failures,
    load_repair_results,
    load_results,
)
from timetabler.experiments.runner import run_suite
from timetabler.experiments.suites import RunSpec, ScenarioSpec, e9_scenarios
from timetabler.experiments import worker

_FAKE_COUNTER = 0


def fake_solve(spec: RunSpec, results_dir: str | Path) -> dict:
    global _FAKE_COUNTER
    _FAKE_COUNTER += 1
    results_path = Path(results_dir)
    if spec.seed == 1 and not (results_path / "retry-ok").exists():
        raise RuntimeError("simulated failure")
    runs = results_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{spec.run_id}.json").write_text(
        json.dumps({"run_id": spec.run_id, "count": _FAKE_COUNTER}), encoding="utf-8"
    )
    row = {column: "" for column in RESULT_COLUMNS}
    row.update(
        {
            "run_id": spec.run_id,
            "experiment": spec.experiment,
            "config_key": spec.config_key,
            "algorithm": spec.algorithm,
            "dataset_id": spec.dataset_id,
            "seed": spec.seed,
            "budget_mode": spec.budget.mode,
            "hard_violations": 0,
            "soft_total": 1.0,
            "total_cost": 1.0,
            "feasible": True,
            "runtime_s": 0.1,
            "evaluations": 1,
            "deterministic": True,
            "verified": True,
            "stress": spec.stress,
            "solver_code_hash": "fake",
        }
    )
    return {"ok": True, "run_id": spec.run_id, "task": "solve", "row": row, "pid": os.getpid()}


def fake_repair(
    scenario: ScenarioSpec,
    results_dir: str | Path,
    *,
    dataset_id: str,
    baseline_run_id: str,
    resolve_evals: int,
) -> dict:
    results_path = Path(results_dir)
    runs = results_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rows = []
    for strategy in ("repair", "full_resolve_warm", "full_resolve_cold"):
        run_id = scenario.strategy_run_id(strategy)
        (runs / f"{run_id}.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
        rows.append(
            {
                "scenario": scenario.scenario,
                "scenario_seed": scenario.scenario_seed,
                "kind": scenario.kind,
                "scope": "day",
                "entity_id": dataset_id,
                "n_slots": 2,
                "strategy": strategy,
                "status": "repaired",
                "level_reached": 1,
                "affected_events": "[]",
                "moved_count": 1,
                "neighbourhood_size": 2,
                "moved_fraction": 0.5,
                "perturbation": 0.0,
                "soft_before": 1.0,
                "soft_after": 1.0,
                "delta_soft": 0.0,
                "repair_cost": 1.0,
                "feasible": True,
                "runtime_s": 0.1,
                "evaluations": 1,
                "deterministic": True,
                "run_id": run_id,
            }
        )
    return {"ok": True, "run_id": scenario.task_id, "task": "repair", "rows": rows, "pid": os.getpid()}


def test_runner_resume_and_single_writer(tmp_path: Path) -> None:
    first = run_suite(
        "e1",
        workers=2,
        seeds=[0],
        results_dir=tmp_path,
        allow_dirty=True,
        analyze=False,
        solve_task=fake_solve,
    )
    assert first.completed == 4 and first.failed == 0
    frame = load_results(tmp_path / "results.csv")
    assert len(frame) == 4
    assert set(frame["run_id"]) == {
        "exp-e1-ga-default-time60-base-s0",
        "exp-e1-sa-default-time60-base-s0",
        "exp-e1-ga-default-evals30000-base-s0",
        "exp-e1-sa-default-evals30000-base-s0",
    }

    second = run_suite(
        "e1",
        workers=2,
        seeds=[0],
        results_dir=tmp_path,
        allow_dirty=True,
        analyze=False,
        solve_task=fake_solve,
    )
    assert second.completed == 0 and second.skipped == 4
    assert len(load_results(tmp_path / "results.csv")) == 4


def test_runner_failures_and_retry(tmp_path: Path) -> None:
    first = run_suite(
        "e1",
        workers=2,
        seeds=[0, 1],
        results_dir=tmp_path,
        allow_dirty=True,
        analyze=False,
        solve_task=fake_solve,
    )
    assert first.failed == 4 and first.completed == 4
    failures = load_failures(tmp_path / "failures.csv")
    assert len(failures) == 4

    (tmp_path / "retry-ok").write_text("ok", encoding="utf-8")
    second = run_suite(
        "e1",
        workers=2,
        seeds=[0, 1],
        results_dir=tmp_path,
        allow_dirty=True,
        analyze=False,
        retry_failed=True,
        solve_task=fake_solve,
    )
    assert second.completed == 4 and second.failed == 0
    assert len(load_results(tmp_path / "results.csv")) == 8
    assert load_failures(tmp_path / "failures.csv").empty
    assert len(load_failures(tmp_path / "failures_resolved.csv")) == 4


def test_impossible_scenario_outcome_is_complete_for_resume(tmp_path: Path) -> None:
    scenario = e9_scenarios()[7]
    runs = tmp_path / "runs"
    runs.mkdir()
    for strategy in ("repair", "full_resolve_warm", "full_resolve_cold"):
        run_id = scenario.strategy_run_id(strategy)
        row = {column: "" for column in REPAIR_COLUMNS}
        row.update(
            {
                "scenario": scenario.scenario,
                "scenario_seed": scenario.scenario_seed,
                "kind": scenario.kind,
                "scope": "week",
                "entity_id": "T-035",
                "n_slots": 30,
                "strategy": strategy,
                "status": "impossible",
                "level_reached": 0,
                "affected_events": "[]",
                "feasible": False,
                "runtime_s": 0.01,
                "evaluations": 0,
                "deterministic": True,
                "run_id": run_id,
            }
        )
        append_repair_result(tmp_path / "repair_results.csv", row)
        if strategy == "repair":
            (runs / f"{run_id}.impossible.json").write_text(
                json.dumps({"run_id": run_id, "status": "impossible"}), encoding="utf-8"
            )
        else:
            (runs / f"{run_id}.json").write_text(
                json.dumps({"run_id": run_id}), encoding="utf-8"
            )

    assert scenario.task_id in runner._completed_scenarios(tmp_path, [scenario])


def test_impossible_repair_persists_sidecar_without_saving_run(
    tmp_path: Path, tiny_problem, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = e9_scenarios()[7]
    disruption = SimpleNamespace(kind="teacher_unavailable", slots=tuple(range(30)), entity_id="T-035")
    issue = SimpleNamespace(
        model_dump=lambda **_kwargs: {
            "level": "ERROR",
            "code": "E_TEACHER_OVERLOAD",
            "entity_id": "T-035",
            "message": "no weekly availability",
        }
    )
    result = SimpleNamespace(
        status="impossible",
        solution=None,
        disruption=disruption,
        level_reached=0,
        affected_events=("event-1",),
        moved_count=0,
        neighbourhood_size=1,
        moved_fraction=0.0,
        perturbation=0.0,
        soft_before=1.0,
        soft_after=None,
        delta_soft=None,
        repair_cost=None,
        feasible=False,
        runtime_s=0.012,
        evaluations=0,
        deterministic=True,
        issues=[issue],
        unplaceable=[SimpleNamespace(event_id="event-1", reason="no legal slot")],
    )
    monkeypatch.setattr(
        worker.registry,
        "save_repair_run",
        lambda *args, **kwargs: pytest.fail("impossible outcomes must not call save_repair_run"),
    )

    run_id = scenario.strategy_run_id("repair")
    row = worker._persist_repair_outcome(
        scenario, "repair", result, tiny_problem, tmp_path, run_id, "base"
    )
    assert row["status"] == "impossible" and row["feasible"] is False
    for key in ("moved_count", "moved_fraction", "perturbation", "soft_after", "delta_soft", "repair_cost"):
        assert row[key] == ""
    assert row["runtime_s"] == 0.012 and row["evaluations"] == 0
    sidecar = json.loads((tmp_path / f"{run_id}.impossible.json").read_text(encoding="utf-8"))
    assert sidecar["reason_codes"] == ["E_TEACHER_OVERLOAD"]


def test_runner_dry_run_and_smoke_plan(tmp_path: Path) -> None:
    summary = run_suite(
        "all",
        workers=1,
        results_dir=tmp_path,
        dry_run=True,
        allow_dirty=True,
        analyze=False,
    )
    assert summary.dry_run is True
    assert summary.planned_by_experiment["e1"] == 40
    assert summary.planned_by_experiment["e3"] == 6
    assert summary.planned_by_experiment["e5"] == 100
    assert summary.planned_by_experiment["e9"] == 20
    assert summary.planned == 262 + 20
    assert not (tmp_path / "results.csv").exists()

    smoke = run_suite(
        "all",
        workers=1,
        results_dir=tmp_path,
        smoke=True,
        dry_run=True,
        allow_dirty=True,
        analyze=False,
    )
    assert smoke.planned == 12


def test_runner_freeze_guard(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(manifest, "git_info", lambda: {"git_commit": "x", "git_dirty": True})
    with pytest.raises(RuntimeError, match="dirty"):
        run_suite(
            "e1",
            workers=1,
            seeds=[0],
            results_dir=tmp_path,
            allow_dirty=False,
            analyze=False,
            solve_task=fake_solve,
        )


def test_runner_each_task_gets_a_fresh_process(tmp_path: Path) -> None:
    summary = run_suite(
        "e1",
        workers=3,
        seeds=[0],
        results_dir=tmp_path,
        allow_dirty=True,
        analyze=False,
        solve_task=fake_solve,
    )
    assert summary.completed == 4
    assert len(summary.worker_pids) == 4
    counts = [
        json.loads(path.read_text(encoding="utf-8"))["count"]
        for path in sorted((tmp_path / "runs").glob("*.json"))
    ]
    assert counts == [1] * 4


def test_runner_e9_scenarios(tmp_path: Path) -> None:
    # Seed the reused E9 baseline record and a matching results row.
    baseline = "exp-e1-sa-default-evals30000-base-s0"
    runs = tmp_path / "runs"
    runs.mkdir(parents=True)
    (runs / f"{baseline}.json").write_text(json.dumps({"run_id": baseline}), encoding="utf-8")
    row = {column: "" for column in RESULT_COLUMNS}
    row.update({"run_id": baseline, "role": "baseline"})
    from timetabler.experiments.results import append_result

    append_result(
        tmp_path / "results.csv",
        {**row, **{"metric": 1}},
    )
    summary = run_suite(
        "e9",
        workers=1,
        seeds=[0, 1],
        results_dir=tmp_path,
        allow_dirty=True,
        analyze=False,
        solve_task=fake_solve,
        repair_task=fake_repair,
    )
    assert summary.completed == 2
    repair = load_repair_results(tmp_path / "repair_results.csv")
    assert len(repair) == 6
    assert set(repair["strategy"]) == {"repair", "full_resolve_warm", "full_resolve_cold"}
