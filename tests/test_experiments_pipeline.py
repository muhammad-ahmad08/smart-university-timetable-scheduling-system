"""Slow end-to-end Spec 7 pipeline checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.services.analytics_service import load_results_csv
from timetabler.experiments.__main__ import main
from timetabler.experiments.integrity import replay, report_pack, verify_results
from timetabler.experiments.results import REPAIR_COLUMNS, append_repair_result
from timetabler.experiments.runner import run_suite


@pytest.mark.slow
def test_smoke_end_to_end_and_tampered_placement(tmp_path: Path) -> None:
    results = tmp_path / "results_smoke"
    summary = run_suite(
        "all",
        workers=2,
        smoke=True,
        results_dir=results,
        resolve_evals=200,
        allow_dirty=True,
        command="pytest smoke",
    )
    assert summary.completed == 12 and summary.failed == 0
    assert (results / "results.csv").is_file()
    assert (results / "repair_results.csv").is_file()
    assert (results / "manifest.json").is_file()
    for index in range(10):
        assert (results / "tables" / f"T{index}.csv").is_file()
    for index in range(1, 10):
        assert (results / "figures" / f"F{index}.png").is_file()
        assert (results / "figures" / f"F{index}.json").is_file()
    assert (results / "captions.md").is_file()
    assert (results / "numbers.json").is_file()
    assert (results / "analysis_report.md").is_file()

    verification = verify_results(results)
    assert verification.ok, verification.errors
    assert verification.checked == 16
    assert not verification.flagged
    frame = load_results_csv(results / "results.csv")
    assert not frame.empty and "run_id" in frame

    replay_report = replay(results, n=2)
    assert replay_report.ok, replay_report.errors
    assert replay_report.checked == 2

    packed = report_pack(results, tmp_path / "report")
    assert Path(packed["out_dir"]).is_dir()
    assert (tmp_path / "report" / "figures" / "F1.png").is_file()
    assert (tmp_path / "report" / "tables" / "T0.csv").is_file()

    tampered = tmp_path / "tampered"
    shutil.copytree(results, tampered)
    run_id = "exp-e1-ga-default-evals2000-scaled_50-s0"
    record_path = tampered / "runs" / f"{run_id}.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["placements"][0][1] = 99999
    record_path.write_text(json.dumps(record), encoding="utf-8")
    bad = verify_results(tampered)
    assert not bad.ok
    assert any(error["run_id"] == run_id for error in bad.errors)
    assert main(["verify-results", "--results-dir", str(tampered)]) == 1


def test_dry_run_plan_is_deterministic(tmp_path: Path) -> None:
    first = run_suite("all", workers=1, results_dir=tmp_path, dry_run=True, allow_dirty=True, analyze=False)
    second = run_suite("all", workers=1, results_dir=tmp_path, dry_run=True, allow_dirty=True, analyze=False)
    assert first.planned_task_ids == second.planned_task_ids
    assert first.planned_by_experiment == second.planned_by_experiment
    assert len(first.planned_task_ids) == first.planned


def test_verify_impossible_outcome_sidecar_and_csv_agreement(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    run_id = "exp-e9-scenario7-teacher_unavailable-s7-repair"
    row = {column: "" for column in REPAIR_COLUMNS}
    row.update(
        {
            "scenario": 7,
            "scenario_seed": 7,
            "kind": "teacher_unavailable",
            "scope": "week",
            "entity_id": "T-035",
            "n_slots": 30,
            "strategy": "repair",
            "status": "impossible",
            "level_reached": 0,
            "affected_events": "[]",
            "feasible": False,
            "runtime_s": 0.011,
            "evaluations": 0,
            "deterministic": True,
            "run_id": run_id,
        }
    )
    append_repair_result(tmp_path / "repair_results.csv", row)
    expected_fields = (
        "run_id", "scenario", "strategy", "status", "feasible", "runtime_s", "evaluations"
    )
    sidecar = {
        "run_id": run_id,
        "status": "impossible",
        "reason_codes": ["E_TEACHER_OVERLOAD"],
        "issues": [],
        "unplaceable": [],
        "row": {field: row[field] for field in expected_fields},
    }
    (runs / f"{run_id}.impossible.json").write_text(json.dumps(sidecar), encoding="utf-8")

    report = verify_results(tmp_path)
    assert report.ok, report.errors
    assert report.details["impossible_outcomes"] == 1

    repair_csv = tmp_path / "repair_results.csv"
    content = repair_csv.read_text(encoding="utf-8")
    repair_csv.write_text(content.replace("0.011", "0.012"), encoding="utf-8")
    tampered = verify_results(tmp_path)
    assert not tampered.ok
    assert any(error["field"] == "impossible_outcome" for error in tampered.errors)
