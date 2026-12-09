"""Spec 7 result schema, append/resume and manifest tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from timetabler.experiments.manifest import (
    build_manifest,
    calibration_warning,
    dependency_versions,
    git_info,
    solver_code_hash,
)
from timetabler.experiments.results import (
    FAILURE_COLUMNS,
    REPAIR_COLUMNS,
    RESULT_COLUMNS,
    append_failure,
    append_result,
    load_failures,
    load_results,
    row_from_result,
    write_results,
)
from timetabler.experiments.suites import e1_specs
from timetabler.solvers import solve


def test_result_schema_is_fixed_and_row_math_is_consistent(tiny_problem) -> None:
    spec = next(spec for spec in e1_specs() if spec.algorithm == "ga" and spec.seed == 0 and spec.budget.mode == "evals")
    result = solve(
        tiny_problem,
        {
            "population": 4,
            "max_evaluations": 8,
            "time_budget_s": None,
            "stagnation_generations": 100000,
        },
        seed=0,
    )
    row = row_from_result(spec, result, solver_code_hash="abc")
    assert tuple(row) == RESULT_COLUMNS
    assert row["run_id"] == spec.run_id
    assert row["soft_total"] + tiny_problem.config.hard_weight * row["hard_violations"] == pytest.approx(
        row["total_cost"]
    )
    assert row["student_score"] == pytest.approx(
        row["s1"] + row["s2"] + row["s5"] + row["s7"]
    )
    assert row["teacher_score"] == pytest.approx(row["s3"] + row["s6"])
    assert row["s11"] >= 0.0 and row["w11"] >= 0.0
    assert row["params_json"].startswith("{")
    assert row["time_to_5pct_s"] is None


def test_append_load_truncated_line_and_atomic_rewrite(tmp_path: Path, tiny_problem) -> None:
    path = tmp_path / "results.csv"
    spec = e1_specs()[0]
    result = solve(tiny_problem, {"population": 4, "max_evaluations": 8}, seed=0)
    row = row_from_result(spec, result, solver_code_hash="abc")
    append_result(path, row)
    append_result(path, {**row, "run_id": "second"})
    assert list(load_results(path)["run_id"]) == [row["run_id"], "second"]

    with path.open("a", encoding="utf-8") as handle:
        handle.write("truncated,row,without,enough,fields\n")
    frame = load_results(path)
    assert list(frame["run_id"]) == [row["run_id"], "second"]

    frame.loc[frame["run_id"] == row["run_id"], "verified"] = True
    write_results(path, frame)
    reloaded = load_results(path)
    assert list(reloaded.columns) == list(RESULT_COLUMNS)
    assert bool(reloaded.loc[reloaded["run_id"] == row["run_id"], "verified"].iloc[0]) is True


def test_failure_csv_schema(tmp_path: Path) -> None:
    path = tmp_path / "failures.csv"
    append_failure(
        path,
        {
            "run_id": "exp-x",
            "task": "solve",
            "exception": "boom",
            "traceback": "trace",
            "timestamp": "now",
        },
    )
    frame = load_failures(path)
    assert list(frame.columns) == list(FAILURE_COLUMNS)
    assert frame.iloc[0]["exception"] == "boom"
    assert len(REPAIR_COLUMNS) == 23


def test_manifest_hash_is_deterministic_and_fields_exist() -> None:
    first = solver_code_hash()
    second = solver_code_hash()
    assert first == second
    assert len(first) == 64
    assert git_info().keys() == {"git_commit", "git_dirty"}
    assert dependency_versions()["python"]
    manifest = build_manifest(
        workers=2,
        budgets={"T": 60, "N": 30000},
        seeds=[0, 1],
        suite="smoke",
        dataset_ids=["scaled_50"],
        run_counts={"e1": 40},
    )
    for key in (
        "git_commit",
        "git_dirty",
        "solver_code_hash",
        "dependencies",
        "machine",
        "datasets",
        "config",
        "run_counts",
        "history",
    ):
        assert key in manifest
    assert manifest["datasets"]["scaled_50"]["events"] > 0
    assert manifest["config"]["weights"]["S1"] == 10.0
    json.dumps(manifest)


def test_calibration_warning_threshold() -> None:
    assert calibration_warning(0.79) is not None
    assert calibration_warning(0.8) is None
    assert calibration_warning(1.2) is None
