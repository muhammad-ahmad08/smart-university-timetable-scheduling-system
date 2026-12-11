"""Analysis pipeline: derived columns, tables, figures and summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from timetabler.constraints import evaluate
from timetabler.data import load_dataset
from timetabler.experiments import registry
from timetabler.experiments.datasets import dataset as load_named_dataset
from timetabler.experiments.analysis import diagnosis as diagnosis_module
from timetabler.experiments.analysis.curves import (
    BEST_KNOWN_GROUP_KEYS,
    best_known_soft,
    median_ga_soft,
    result_group_key,
    time_to_thresholds,
)
from timetabler.experiments.analysis.figures import build_all_figures, write_figure
from timetabler.experiments.analysis.summary import (
    build_analysis_report,
    build_numbers,
    teacher_group_tests,
    write_summary,
)
from timetabler.experiments.analysis.tables import (
    build_all_tables,
    table_e3_timing,
    write_table,
)
from timetabler.experiments.fairness import fairness_summary, teacher_fairness
from timetabler.experiments.results import load_repair_results, load_results, write_results
from timetabler.experiments.style import caption
from timetabler.model import build_problem, expand_events, verify


def _history_rows(path: Path) -> list[dict[str, float]]:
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


def _attach_impossible_reasons(results_path: Path, repair: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable reasons from impossible-outcome sidecars for reporting."""

    if repair.empty:
        repair["impossible_reason"] = pd.Series(dtype=str)
        return repair
    reasons_by_id: dict[str, str] = {}
    for sidecar_path in (results_path / "runs").glob("*.impossible.json"):
        try:
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        details = [str(code) for code in payload.get("reason_codes", [])]
        details.extend(
            str(issue.get("message", ""))
            for issue in payload.get("issues", [])
            if issue.get("message")
        )
        details.extend(
            f"{item.get('event_id')}: {item.get('reason')}"
            for item in payload.get("unplaceable", [])
        )
        reasons_by_id[str(payload.get("run_id", sidecar_path.name))] = "; ".join(
            dict.fromkeys(details)
        )
    repair = repair.copy()
    mapped = repair["run_id"].astype(str).map(reasons_by_id)
    repair["impossible_reason"] = mapped.astype("string").fillna("").astype(str)
    return repair


def _update_derived(results_path: Path, results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    derived_columns = (
        "time_to_5pct_s", "evals_to_5pct",
        "time_to_10pct_s", "evals_to_10pct",
        "time_to_25pct_s", "evals_to_25pct",
        "time_to_50pct_s", "evals_to_50pct",
        "time_to_ga_median_s", "evals_to_ga_median",
    )
    for column in derived_columns:
        results[column] = None
    records = results.to_dict("records")
    best = best_known_soft(records, group_keys=BEST_KNOWN_GROUP_KEYS)
    ga_medians = median_ga_soft(records, group_keys=BEST_KNOWN_GROUP_KEYS)
    runs_dir = results_path / "runs"
    for index, row in results.iterrows():
        row_record = row.to_dict()
        key = result_group_key(row_record, BEST_KNOWN_GROUP_KEYS)
        history_path = runs_dir / f"{row['run_id']}.history.csv"
        history = _history_rows(history_path)
        derived = time_to_thresholds(history, best.get(key), ga_medians.get(key))
        for column, value in derived.items():
            results.at[index, column] = value
    write_results(results_path / "results.csv", results)
    return results


def _record_and_problem(results_path: Path, run_id: str):
    record_path = results_path / "runs" / f"{run_id}.json"
    if not record_path.is_file():
        return None, None
    record = registry.RunRecord(**json.loads(record_path.read_text(encoding="utf-8")))
    snapshot = results_path / "runs" / "datasets" / record.dataset_fingerprint
    dataset, report = load_dataset(snapshot)
    if dataset is None:
        return record, None
    problem = build_problem(dataset)
    try:
        _, solution = registry.load_run(run_id, problem, results_path / "runs")
    except ValueError:
        return record, None
    return record, (problem, solution)


def _fairness_table(results_path: Path, results: pd.DataFrame) -> pd.DataFrame:
    columns = ["algorithm", "group_kind", "group", "n", "mean_penalty", "gini", "max_mean_ratio"]
    if results.empty:
        return pd.DataFrame(columns=columns)
    e1 = results[(results["experiment"] == "e1") & (results["feasible"] == True)]  # noqa: E712
    rows: list[dict[str, Any]] = []
    for row in e1.itertuples():
        _record, loaded = _record_and_problem(results_path, row.run_id)
        if loaded is None:
            continue
        problem, solution = loaded
        frame = teacher_fairness(problem, solution, evaluate(problem, solution))
        summary = fairness_summary(frame)
        for kind, key in (("by_rank", "rank"), ("by_employment", "employment")):
            for group_name, stats in summary.get(kind, {}).items():
                rows.append(
                    {
                        "algorithm": row.algorithm,
                        "group_kind": key,
                        "group": group_name,
                        "n": stats["n"],
                        "mean_penalty": stats["mean"],
                        "gini": stats["gini"],
                        "max_mean_ratio": stats["max_mean_ratio"],
                    }
                )
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(["algorithm", "group_kind", "group"], sort=True)
        .agg(
            n=("n", "sum"),
            mean_penalty=("mean_penalty", "mean"),
            gini=("gini", "mean"),
            max_mean_ratio=("max_mean_ratio", "mean"),
        )
        .reset_index()
        .reindex(columns=columns)
    )


def _teacher_mean_penalties(results_path: Path, results: pd.DataFrame) -> pd.DataFrame:
    """Average each teacher's attributed penalty across feasible E1 runs."""

    columns = ["teacher_id", "rank", "employment", "mean_penalty", "n_runs"]
    if results.empty:
        return pd.DataFrame(columns=columns)
    e1 = results[
        (results["experiment"] == "e1")
        & (results["feasible"] == True)  # noqa: E712
    ]
    frames: list[pd.DataFrame] = []
    for row in e1.itertuples():
        _record, loaded = _record_and_problem(results_path, row.run_id)
        if loaded is None:
            continue
        problem, solution = loaded
        per_run = teacher_fairness(problem, solution, evaluate(problem, solution))
        per_run["run_id"] = row.run_id
        frames.append(per_run)
    if not frames:
        return pd.DataFrame(columns=columns)
    raw = pd.concat(frames, ignore_index=True)
    return (
        raw.groupby("teacher_id", sort=True)
        .agg(
            rank=("rank", "first"),
            employment=("employment", "first"),
            mean_penalty=("penalty", "mean"),
            n_runs=("run_id", "nunique"),
        )
        .reset_index()
        .reindex(columns=columns)
    )


def _capacity_pool_summary(results_path: Path, repair: pd.DataFrame) -> dict[str, Any] | None:
    """Compute before/after capacity-pool pressure for stored E9 scenario 13."""

    partial = repair[
        (repair["scenario"] == 13)
        & (repair["strategy"] == "repair")
    ] if not repair.empty else repair
    if partial.empty:
        return None
    run_id = str(partial.iloc[0]["run_id"])
    record_path = results_path / "runs" / f"{run_id}.json"
    if not record_path.is_file():
        return None
    record = registry.RunRecord(**json.loads(record_path.read_text(encoding="utf-8")))
    after_dataset, report = load_dataset(
        results_path / "runs" / "datasets" / record.dataset_fingerprint
    )
    if after_dataset is None:
        return None
    before_dataset = load_named_dataset("base")

    def summarize(dataset) -> dict[str, Any]:
        events = expand_events(dataset)
        total_slots = dataset.config.total_slots
        by_type: dict[str, dict[str, Any]] = {}
        for room_type in ("lecture", "lab"):
            typed_events = [event for event in events if event.room_type == room_type]
            rooms = [room for room in dataset.rooms.values() if room.type == room_type]
            large_events = [event for event in typed_events if event.audience_size >= 50]
            requires_55 = [event for event in typed_events if event.audience_size > 30]
            capacity55 = [room for room in rooms if room.capacity >= 50]
            capacity30 = [room for room in rooms if room.capacity <= 30]
            cap55_slots = sum(total_slots - len(set(room.closed_slots)) for room in capacity55)
            cap30_slots = sum(total_slots - len(set(room.closed_slots)) for room in capacity30)
            cap55_demand = sum(event.duration for event in requires_55)
            cap30_demand = sum(event.duration for event in typed_events if event.audience_size <= 30)
            type_demand = sum(event.duration for event in typed_events)
            type_slots = sum(
                total_slots - len(set(room.closed_slots)) for room in rooms
            )
            by_type[room_type] = {
                "events_audience_ge_50": len(large_events),
                "slots_audience_ge_50": sum(event.duration for event in large_events),
                "events_requiring_capacity_55": len(requires_55),
                "slots_requiring_capacity_55": cap55_demand,
                "capacity_55_rooms": len(capacity55),
                "capacity_55_available_room_slots": cap55_slots,
                "capacity_55_demand_utilization": cap55_demand / cap55_slots if cap55_slots else None,
                "capacity_30_rooms": len(capacity30),
                "capacity_30_available_room_slots": cap30_slots,
                "capacity_30_compatible_demand_slots": cap30_demand,
                "room_type_demand_slots": type_demand,
                "room_type_available_room_slots": type_slots,
                "room_type_utilization": type_demand / type_slots if type_slots else None,
            }
        room = dataset.rooms.get("R-107")
        return {
            "by_room_type": by_type,
            "R-107": None if room is None else {
                "room_type": room.type,
                "capacity": room.capacity,
                "closed_slots": len(room.closed_slots),
                "available_slots": total_slots - len(set(room.closed_slots)),
            },
        }

    return {"before": summarize(before_dataset), "after": summarize(after_dataset)}


def _diagnosis_table(results_path: Path, results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "run_id", "event_id", "teacher_id", "room_type", "capacity_class",
        "audience_size", "shared_elective", "is_lab_block", "domain_size",
        "teacher_availability_ratio", "suitable_rooms", "room_class_utilization",
        "clash_count", "clash_slot", "clash_day", "clash_day_index",
        "clash_period", "clash_period_index", "category",
    ]
    if results.empty:
        return pd.DataFrame(columns=columns)
    stress = results[(results["stress"] == True) & (results["hard_violations"] > 0)]  # noqa: E712
    rows: list[dict[str, Any]] = []
    for row in stress.itertuples():
        _record, loaded = _record_and_problem(results_path, row.run_id)
        if loaded is None:
            continue
        problem, solution = loaded
        report = verify(problem, solution)
        slots_by_event: dict[str, list[int]] = {}
        for violation in report.violations:
            for event_id in violation.event_ids:
                slots_by_event.setdefault(event_id, []).append(int(violation.slot))
        for event_id in sorted(slots_by_event):
            if event_id not in problem.event_by_id:
                continue
            clash_slots = sorted(set(slots_by_event[event_id]))
            features = diagnosis_module.diagnose_event(
                problem, event_id, clash_slot=clash_slots[0]
            )
            features["run_id"] = row.run_id
            features["clash_count"] = len(clash_slots)
            rows.append(features)
    return pd.DataFrame(rows, columns=columns)


def _histories(results_path: Path, results: pd.DataFrame) -> dict[str, list[list[dict[str, float]]]]:
    histories: dict[str, list[list[dict[str, float]]]] = {"ga": [], "sa": []}
    if results.empty:
        return histories
    e1 = results[(results["experiment"] == "e1") & (results["budget_mode"] == "time")]
    for row in e1.itertuples():
        history = _history_rows(results_path / "runs" / f"{row.run_id}.history.csv")
        if history:
            histories.setdefault(row.algorithm, []).append(history)
    return histories


def _caption_text(name: str, manifest_payload: dict[str, Any] | None, n: int) -> str:
    commit = (manifest_payload or {}).get("git_commit") or "unknown"
    return caption(
        experiment=name,
        dataset="base/scaled_50/scaled_150",
        seeds="0-9 (E5 0-4, E8 0-2, E9 0-19)",
        budget="time and evaluations budgets from manifest",
        n=n,
        commit=str(commit),
    )


def analyze_results(
    results_dir: str | Path = "results",
    *,
    skip_verify: bool = False,
) -> dict[str, Any]:
    """Build every derived output supported by the available result files."""

    results_path = Path(results_dir)
    results = load_results(results_path / "results.csv")
    repair = _attach_impossible_reasons(
        results_path, load_repair_results(results_path / "repair_results.csv")
    )
    verification = None
    if not skip_verify:
        from timetabler.experiments.integrity import verify_results

        verification = verify_results(results_path).as_dict()
    if not results.empty:
        results = _update_derived(results_path, results)
    manifest_payload: dict[str, Any] | None = None
    manifest_path = results_path / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest_payload = None

    fairness = _fairness_table(results_path, results)
    teacher_means = _teacher_mean_penalties(results_path, results)
    teacher_tests = teacher_group_tests(teacher_means)
    diagnosis = _diagnosis_table(results_path, results)
    capacity_summary = _capacity_pool_summary(results_path, repair)
    if not diagnosis.empty:
        (results_path / "tables").mkdir(parents=True, exist_ok=True)
        diagnosis.to_csv(results_path / "tables" / "diagnosis.csv", index=False)

    tables = build_all_tables(
        results,
        repair,
        manifest_payload,
        fairness=fairness,
        diagnosis=diagnosis,
        teacher_tests=teacher_tests,
        capacity_summary=capacity_summary,
    )
    e3_timing = table_e3_timing(results)
    tables["E3_timing"] = e3_timing
    captions_path = results_path / "captions.md"
    if captions_path.exists():
        captions_path.unlink()
    for name, frame in tables.items():
        table_caption = _caption_text(name, manifest_payload, len(results))
        if name == "E3_timing":
            table_caption += (
                " Compares E3 serial seeds 0-2 with the matching E1 time-mode seeds 0-2."
            )
        if name in {"T2", "F2"}:
            table_caption += (
                " Time-to-X is the first feasible history sample (HV=0) at or below "
                "(1+X%) times the best feasible final soft cost for the same dataset, "
                "budget mode, experiment/config family, weights profile and multipliers; "
                "the GA-median target is the median feasible GA final soft cost within "
                "that same group."
            )
        if name == "T3":
            table_caption += (
                " Growth exponent is the OLS slope of log(runtime) on log(event count), "
                "based on three sizes only (base E1 eval-mode runs plus scaled_50 and scaled_150 E4)."
            )
        if name == "T6":
            table_caption += (
                " Diagnosis rules are ordered: shared elective with <=4 suitable rooms; "
                "3-slot lab block with domain <80; teacher availability ratio <=2.0; "
                "<=4 suitable rooms; room-type utilization >90%; peak clash period "
                "(period indices 2 or 3, selected from the observed upper-quartile E7 "
                "period distribution); otherwise other."
            )
        if name == "T12":
            table_caption += (
                " Tests use one teacher's mean attributed penalty across feasible E1 runs; "
                "teachers, not teacher-by-run observations, are the independent units."
            )
        write_table(
            frame,
            name,
            results_path / "tables",
            caption_text=table_caption,
        )

    figures = build_all_figures(
        results,
        repair,
        histories=_histories(results_path, results),
        fairness=fairness,
        diagnosis=diagnosis,
        manifest_payload=manifest_payload,
    )
    for name, figure in figures.items():
        figure_caption = _caption_text(name, manifest_payload, len(results))
        if name == "F3":
            figure_caption += (
                " Includes base E1 eval-mode runs and scaled E4 runs; the log-log growth "
                "exponent uses three sizes only."
            )
        if name == "F6":
            figure_caption += (
                " E7 event diagnoses use the ordered thresholds documented in T6; "
                "period indices 2 and 3 are the observed peak clash periods."
            )
        write_figure(
            figure,
            name,
            results_path / "figures",
            caption_text=figure_caption,
        )

    numbers = build_numbers(
        results,
        repair,
        manifest_payload=manifest_payload,
        diagnosis=diagnosis,
        teacher_tests=teacher_tests,
        capacity_summary=capacity_summary,
    )
    censored: list[str] = []
    excluded: list[str] = []
    if not results.empty:
        censored = results.loc[results["time_to_5pct_s"].isna(), "run_id"].astype(str).tolist()
        excluded = results.loc[results["deterministic"] == False, "run_id"].astype(str).tolist()  # noqa: E712
    mixed_hashes = False
    if "solver_code_hash" in results and not results.empty:
        mixed_hashes = results["solver_code_hash"].nunique(dropna=True) > 1
    expected = {"e1", "e4", "e5", "e7", "e8", "e9"}
    present = set(results["experiment"].unique()) if not results.empty else set()
    if not repair.empty:
        present.add("e9")
    missing = sorted(expected - present)
    report = build_analysis_report(
        results,
        repair,
        manifest_payload=manifest_payload,
        censored=censored,
        excluded=excluded,
        mixed_hashes=mixed_hashes,
        missing_experiments=missing,
        diagnosis=diagnosis,
        teacher_tests=teacher_tests,
        capacity_summary=capacity_summary,
    )
    write_summary(results_path, numbers, report)

    return {
        "results": results,
        "repair": repair,
        "fairness": fairness,
        "teacher_means": teacher_means,
        "teacher_tests": teacher_tests,
        "capacity_summary": capacity_summary,
        "diagnosis": diagnosis,
        "tables": tables,
        "figures": figures,
        "numbers": numbers,
        "verification": verification,
    }


__all__ = ["analyze_results"]
