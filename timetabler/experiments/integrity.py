"""Independent verification, deterministic replay and preflight helpers."""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from timetabler.constraints import evaluate
from timetabler.data import load_dataset
from timetabler.experiments import manifest as manifest_module
from timetabler.experiments import registry
from timetabler.experiments.datasets import dataset as load_dataset_by_id
from timetabler.experiments.results import (
    load_failures,
    load_repair_results,
    load_results,
    write_results,
)
from timetabler.experiments.runner import estimate_plan
from timetabler.experiments.suites import N_EVALS, T, e9_scenarios, suite_specs
from timetabler.model import build_problem, verify
from timetabler.repair import event_delta, resolve_repair_params
from timetabler.solvers import sa_resolve_params, solve, solve_sa

TOLERANCE = 1e-9


@dataclass
class IntegrityReport:
    """Structured result returned by the integrity checks."""

    checked: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    flagged: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "errors": self.errors,
            "flagged": self.flagged,
            "details": self.details,
        }


def _load_record(results_path: Path, run_id: str) -> registry.RunRecord:
    path = results_path / "runs" / f"{run_id}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return registry.RunRecord(**json.loads(path.read_text(encoding="utf-8")))


def _problem_from_record(results_path: Path, record: registry.RunRecord):
    snapshot = results_path / "runs" / "datasets" / record.dataset_fingerprint
    dataset, report = load_dataset(snapshot)
    if dataset is None:
        raise RuntimeError(
            f"snapshot for {record.run_id} did not load: {report.error_count} error(s)"
        )
    return build_problem(dataset)


def _stored_history(results_path: Path, record: registry.RunRecord) -> list[dict[str, float]]:
    if not record.history_file:
        return []
    path = results_path / "runs" / record.history_file
    if not path.is_file():
        return []
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, float] = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    continue
            rows.append(parsed)
    return rows


def _close(left: Any, right: Any, tolerance: float = TOLERANCE) -> bool:
    try:
        return abs(float(left) - float(right)) <= tolerance
    except (TypeError, ValueError):
        return left == right


def verify_results(results_dir: str | Path = "results") -> IntegrityReport:
    """Re-verify every stored record and compare from-scratch metrics."""

    results_path = Path(results_dir)
    manifest_payload: dict[str, Any] = {}
    manifest_path = results_path / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest_payload = {}
    expected_fingerprints = {
        value.get("fingerprint")
        for value in (manifest_payload.get("datasets") or {}).values()
        if isinstance(value, dict)
    }

    report = IntegrityReport()
    all_json_paths = sorted((results_path / "runs").glob("*.json"))
    impossible_paths = [path for path in all_json_paths if path.name.endswith(".impossible.json")]
    record_paths = [path for path in all_json_paths if not path.name.endswith(".impossible.json")]
    verified_map: dict[str, bool] = {}
    for path in record_paths:
        try:
            record = registry.RunRecord(**json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001 - malformed records are errors
            report.errors.append({"run_id": path.stem, "field": "record", "error": str(exc)})
            continue
        report.checked += 1
        legacy_experiment = (record.extra or {}).get("experiment")
        if (
            expected_fingerprints
            and record.dataset_fingerprint not in expected_fingerprints
            and legacy_experiment not in {"e8", "e9"}
        ):
            report.flagged.append(record.run_id)
        try:
            problem = _problem_from_record(results_path, record)
            _record, solution = registry.load_run(record.run_id, problem, results_path / "runs")
            check = verify(problem, solution)
            cost = evaluate(problem, solution)
            stored = record.metrics
            comparisons = {
                "hard_violations": (stored.get("hard_violations"), check.hard_violations),
                "soft_total": (stored.get("soft_total"), sum(cost.soft_weighted.values())),
                "total": (stored.get("total"), cost.total),
            }
            verification = record.verification or {}
            comparisons["stored_verification_hv"] = (
                verification.get("hard_violations"),
                check.hard_violations,
            )
            for field, (expected, actual) in comparisons.items():
                if not _close(expected, actual):
                    report.errors.append(
                        {
                            "run_id": record.run_id,
                            "field": field,
                            "expected": expected,
                            "actual": actual,
                        }
                    )
            verified_map[record.run_id] = not any(
                error["run_id"] == record.run_id for error in report.errors
            )
        except Exception as exc:  # noqa: BLE001
            report.errors.append({"run_id": record.run_id, "field": "load", "error": str(exc)})
            verified_map[record.run_id] = False

    results_path_csv = results_path / "results.csv"
    if results_path_csv.is_file():
        frame = load_results(results_path_csv)
        if not frame.empty:
            mask = frame["run_id"].isin(verified_map)
            frame.loc[mask, "verified"] = frame.loc[mask, "run_id"].map(verified_map)
            write_results(results_path_csv, frame)
    repair_csv = results_path / "repair_results.csv"
    impossible_by_id: dict[str, Any] = {}
    if repair_csv.is_file():
        repair_frame = load_repair_results(repair_csv)
        for row in repair_frame[repair_frame["status"] == "impossible"].to_dict("records"):
            run_id = str(row.get("run_id", ""))
            impossible_by_id[run_id] = row
            sidecar_path = results_path / "runs" / f"{run_id}.impossible.json"
            if not sidecar_path.is_file():
                report.errors.append(
                    {"run_id": run_id, "field": "impossible_outcome", "error": "sidecar is missing"}
                )
                continue
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if sidecar.get("status") != "impossible" or sidecar.get("run_id") != run_id:
                    raise ValueError("sidecar run_id/status does not match the CSV row")
                if not sidecar.get("reason_codes") and not sidecar.get("unplaceable"):
                    raise ValueError("impossible sidecar has no recorded reason")
                if str(row.get("feasible", "")).lower() not in {"false", "0"}:
                    raise ValueError("impossible CSV row must have feasible=False")
                for field in (
                    "moved_count", "moved_fraction", "perturbation", "soft_after",
                    "delta_soft", "repair_cost",
                ):
                    if pd.notna(row.get(field)) and row.get(field) != "":
                        raise ValueError(f"impossible CSV field {field} must be empty")
                expected_row = sidecar.get("row") or {}
                for field, expected in expected_row.items():
                    actual = row.get(field)
                    if field == "feasible":
                        matches = bool(actual) == bool(expected)
                    elif field in {"scenario", "runtime_s", "evaluations"}:
                        matches = _close(actual, expected)
                    else:
                        matches = str(actual) == str(expected)
                    if not matches:
                        raise ValueError(
                            f"CSV field {field}={actual!r} does not match sidecar {expected!r}"
                        )
                report.checked += 1
            except Exception as exc:  # noqa: BLE001 - an invalid sidecar is an integrity error
                report.errors.append(
                    {"run_id": run_id, "field": "impossible_outcome", "error": str(exc)}
                )
    for sidecar_path in impossible_paths:
        run_id = sidecar_path.name.removesuffix(".impossible.json")
        if run_id not in impossible_by_id:
            report.errors.append(
                {"run_id": run_id, "field": "impossible_outcome", "error": "CSV row is missing"}
            )
    report.details["records"] = len(record_paths)
    report.details["impossible_outcomes"] = len(impossible_paths)
    return report


def replay(results_dir: str | Path = "results", n: int = 3) -> IntegrityReport:
    """Re-run deterministic evals-mode runs and require bit-identical output."""

    results_path = Path(results_dir)
    frame = load_results(results_path / "results.csv")
    report = IntegrityReport()
    if frame.empty:
        report.errors.append({"field": "results", "error": "results.csv is empty or missing"})
        return report
    candidates = frame[
        (frame["budget_mode"] == "evals")
        & (frame["deterministic"] == True)  # noqa: E712
    ].sort_values("run_id")
    chosen = candidates.head(max(1, int(n)))
    for row in chosen.itertuples():
        try:
            record = _load_record(results_path, row.run_id)
            problem = _problem_from_record(results_path, record)
            _record, stored_solution = registry.load_run(record.run_id, problem, results_path / "runs")
            params = dict(record.params)
            if record.algorithm == "ga":
                rerun = solve(problem, params, seed=record.seed)
            else:
                rerun = solve_sa(problem, params, seed=record.seed)
            if list(rerun.best_solution.placements) != list(stored_solution.placements):
                report.errors.append(
                    {"run_id": record.run_id, "field": "placements", "error": "placements differ"}
                )
            stored_history = _stored_history(results_path, record)
            new_history = list(rerun.history)
            if len(stored_history) != len(new_history):
                report.errors.append(
                    {
                        "run_id": record.run_id,
                        "field": "history_length",
                        "expected": len(stored_history),
                        "actual": len(new_history),
                    }
                )
            else:
                for index, (expected, actual) in enumerate(zip(stored_history, new_history)):
                    for key, value in expected.items():
                        if key == "elapsed_s":
                            continue
                        if key not in actual or not _close(value, actual[key], tolerance=1e-9):
                            report.errors.append(
                                {
                                    "run_id": record.run_id,
                                    "field": f"history[{index}].{key}",
                                    "expected": value,
                                    "actual": actual.get(key),
                                }
                            )
                            break
            report.checked += 1
        except Exception as exc:  # noqa: BLE001
            report.errors.append({"run_id": row.run_id, "field": "replay", "error": str(exc)})
    report.details["requested"] = int(n)
    return report


def _measure_repair_delta_scale() -> dict[str, Any]:
    """Measure the repair delta scale by probing the real ``event_delta``.

    Four deterministic probes are run against the base problem: a room-only
    change, a same-day slot change, a day change, and a room-only change of a
    shared (multi-section) event.  The measured values must match the scale the
    repair engine implements; if a probe cannot be built the preflight fails
    loudly instead of guessing.
    """

    problem = build_problem(load_dataset_by_id("base"))
    single_idx = next(
        (index for index, event in enumerate(problem.events) if len(event.section_ids) == 1),
        None,
    )
    multi_idx = next(
        (index for index, event in enumerate(problem.events) if len(event.section_ids) > 1),
        None,
    )
    if single_idx is None or multi_idx is None:
        raise RuntimeError(
            "cannot measure repair delta scale: base dataset needs at least one "
            "single-section event and one multi-section event"
        )
    if len(problem.room_ids) < 2:
        raise RuntimeError(
            "cannot measure repair delta scale: base dataset needs at least two rooms"
        )
    slots_per_day = problem.config.slots_per_day
    measured = {
        "room_only": event_delta(problem, single_idx, (0, 0), (0, 1)),
        "same_day_slot": event_delta(problem, single_idx, (0, 0), (1, 0)),
        "day_change": event_delta(problem, single_idx, (0, 0), (slots_per_day, 0)),
        "extra_section": (
            event_delta(problem, multi_idx, (0, 0), (0, 1))
            - event_delta(problem, single_idx, (0, 0), (0, 1))
        ),
    }
    expected = {
        "room_only": 1,
        "same_day_slot": 2,
        "day_change": 3,
        "extra_section": len(problem.events[multi_idx].section_ids) - 1,
    }
    if measured != expected:
        raise RuntimeError(
            f"unexpected repair delta scale: measured {measured}, expected {expected}"
        )
    return measured


def preflight(
    results_dir: str | Path = "results",
    *,
    suite: str = "all",
    workers: int = 2,
    budget_s: float = T,
    eval_budget: int = N_EVALS,
    calibrate: bool = True,
    save: bool = True,
) -> dict[str, Any]:
    """Collect the pre-run evidence and save it under ``results/``."""

    results_path = Path(results_dir)
    specs = suite_specs(suite, time_s=budget_s, evals=eval_budget)
    scenarios = e9_scenarios() if suite.lower() in {"all", "e9"} else []
    plan = estimate_plan(specs, scenarios)
    payload: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **manifest_module.git_info(),
        "solver_code_hash": manifest_module.solver_code_hash(),
        "dirty_tree": manifest_module.git_info().get("git_dirty"),
        "datasets": manifest_module.dataset_info(("base", "scaled_50", "scaled_150")),
        "config": manifest_module.config_flags(),
        "hard_weight": float(load_dataset_by_id("base").config.hard_weight),
        "lambda_perturbation": float(resolve_repair_params(None)["lambda_perturbation"]),
        "repair_delta_scale": _measure_repair_delta_scale(),
        "planned": plan,
        "calibration": (
            manifest_module.calibrate_machine(workers, seconds=2.0) if calibrate else None
        ),
        "checklist": [
            "advisor decisions logged in docs/decisions.md",
            "no other heavy processes running",
            "clean git tree and frozen solver code",
        ],
    }
    if save:
        results_path.mkdir(parents=True, exist_ok=True)
        (results_path / "preflight.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
    return payload


def status_summary(results_dir: str | Path = "results") -> dict[str, Any]:
    results_path = Path(results_dir)
    frame = load_results(results_path / "results.csv")
    failures = load_failures(results_path / "failures.csv")
    completed = int(len(frame))
    failed = int(len(failures))
    runtimes = frame["runtime_s"].dropna().astype(float) if not frame.empty else frame
    return {
        "results_dir": str(results_path),
        "completed": completed,
        "failed": failed,
        "feasible": int(frame["feasible"].sum()) if not frame.empty else 0,
        "median_runtime_s": float(runtimes.median()) if len(runtimes) else None,
        "mean_runtime_s": float(runtimes.mean()) if len(runtimes) else None,
        "experiments": (
            {str(key): int(value) for key, value in frame["experiment"].value_counts().items()}
            if not frame.empty
            else {}
        ),
    }


def report_pack(
    results_dir: str | Path = "results",
    out_dir: str | Path | None = None,
    *,
    archive_runs: bool = False,
) -> dict[str, Any]:
    """Copy all report assets into a single directory."""

    results_path = Path(results_dir)
    target = Path(out_dir) if out_dir is not None else results_path / "report"
    target.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in ("figures", "tables"):
        source = results_path / name
        if source.is_dir():
            shutil.copytree(source, target / name, dirs_exist_ok=True)
            copied.append(name)
    for name in ("captions.md", "numbers.json", "numbers.md", "manifest.json", "analysis_report.md"):
        source = results_path / name
        if source.is_file():
            shutil.copy2(source, target / name)
            copied.append(name)
    if archive_runs and (results_path / "runs").is_dir():
        archive = results_path / "runs_archive.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
            for path in sorted((results_path / "runs").rglob("*")):
                if path.is_file():
                    handle.write(path, path.relative_to(results_path / "runs"))
        copied.append("runs_archive.zip")
    return {"out_dir": str(target), "copied": copied}


__all__ = [
    "IntegrityReport",
    "preflight",
    "replay",
    "report_pack",
    "status_summary",
    "verify_results",
]
