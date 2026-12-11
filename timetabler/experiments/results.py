"""On-disk experiment result schemas and single-writer append helpers.

The parent process is the only writer of ``results.csv`` and
``repair_results.csv``; workers return plain dictionaries.  Keeping the schema
in one module makes the CSV header, table builders and tests agree exactly.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from .suites import RunSpec, ScenarioSpec

SCALES = {"base": 1.0, "scaled_50": 0.5, "scaled_150": 1.5}

SOFT_TERMS = tuple(f"S{i}" for i in range(1, 12))

_NON_NUMERIC_RESULT_COLUMNS = {
    "run_id",
    "experiment",
    "config_key",
    "factor",
    "level",
    "algorithm",
    "dataset_id",
    "budget_mode",
    "weights_profile",
    "weight_multipliers",
    "stop_reason",
    "params_json",
    "solver_code_hash",
    "verified",
    "feasible",
    "deterministic",
    "stress",
}
_BOOLEAN_RESULT_COLUMNS = ("feasible", "deterministic", "verified", "stress")

_NON_NUMERIC_REPAIR_COLUMNS = {
    "kind",
    "scope",
    "entity_id",
    "strategy",
    "status",
    "affected_events",
    "run_id",
}
_BOOLEAN_REPAIR_COLUMNS = ("feasible", "deterministic")

RESULT_COLUMNS: tuple[str, ...] = (
    "run_id", "experiment", "config_key", "factor", "level", "algorithm",
    "dataset_id", "scale", "seed", "budget_mode", "time_budget_s",
    "max_evaluations", "weights_profile", "weight_multipliers",
    "hard_violations", "h1", "h2", "h4", "h10", "soft_total", "total_cost",
    "feasible", *[f"s{i}" for i in range(1, 12)], *[f"w{i}" for i in range(1, 12)],
    "runtime_s", "evaluations", "full_evaluations", "delta_evaluations",
    "evals_per_s", "stop_reason", "deterministic", "time_to_first_feasible_s",
    "evals_to_first_feasible", "time_to_5pct_s", "evals_to_5pct",
    "time_to_10pct_s", "evals_to_10pct", "time_to_25pct_s", "evals_to_25pct",
    "time_to_50pct_s", "evals_to_50pct", "time_to_ga_median_s", "evals_to_ga_median",
    "iterations_or_generations", "final_temperature", "reheats", "student_score",
    "teacher_score", "verified", "stress", "solver_code_hash", "params_json",
)

REPAIR_COLUMNS: tuple[str, ...] = (
    "scenario", "scenario_seed", "kind", "scope", "entity_id", "n_slots",
    "strategy", "status", "level_reached", "affected_events", "moved_count",
    "neighbourhood_size", "moved_fraction", "perturbation", "soft_before",
    "soft_after", "delta_soft", "repair_cost", "feasible", "runtime_s",
    "evaluations", "deterministic", "run_id",
)

FAILURE_COLUMNS: tuple[str, ...] = ("run_id", "task", "exception", "traceback", "timestamp")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _scope(slots: Sequence[int], total_slots: int, slots_per_day: int) -> str:
    unique = sorted(set(int(slot) for slot in slots))
    if len(unique) == total_slots:
        return "week"
    if unique and len(unique) == slots_per_day and len({slot // slots_per_day for slot in unique}) == 1:
        return "day"
    return "slots"


def _iteration_or_generation(result: Any) -> int:
    history = list(getattr(result, "history", []) or [])
    if history:
        last = history[-1]
        if "generation" in last:
            return int(last["generation"])
        if "iteration" in last:
            return int(last["iteration"])
    return int(getattr(result, "evaluations", 0))


def row_from_result(
    spec: RunSpec,
    result: Any,
    *,
    solver_code_hash: str,
    verified: bool | None = None,
) -> dict[str, Any]:
    """Build one ``results.csv`` row from a SolveResult."""

    cost = result.best_cost
    normalized = cost.soft_normalized
    weighted = cost.soft_weighted
    hard_by_type = cost.hard_by_type
    runtime = float(result.runtime_s)
    evaluations = int(result.evaluations)
    row: dict[str, Any] = {
        "run_id": spec.run_id,
        "experiment": spec.experiment,
        "config_key": spec.config_key,
        "factor": spec.factor,
        "level": spec.level,
        "algorithm": spec.algorithm,
        "dataset_id": spec.dataset_id,
        "scale": SCALES.get(spec.dataset_id),
        "seed": spec.seed,
        "budget_mode": spec.budget.mode,
        "time_budget_s": spec.budget.time_s,
        "max_evaluations": spec.budget.evals,
        "weights_profile": spec.weights_profile,
        "weight_multipliers": _json(spec.weight_multipliers),
        "hard_violations": int(cost.hard_violations),
        "h1": int(hard_by_type.get("H1", 0)),
        "h2": int(hard_by_type.get("H2", 0)),
        "h4": int(hard_by_type.get("H4", 0)),
        "h10": int(hard_by_type.get("H10", 0)),
        "soft_total": float(sum(weighted.values())),
        "total_cost": float(cost.total),
        "feasible": bool(result.feasible),
        "runtime_s": runtime,
        "evaluations": evaluations,
        "full_evaluations": int(result.full_evaluations),
        "delta_evaluations": int(result.delta_evaluations),
        "evals_per_s": (evaluations / runtime) if runtime > 0 else 0.0,
        "stop_reason": result.stop_reason,
        "deterministic": bool(result.deterministic),
        "time_to_first_feasible_s": result.time_to_first_feasible_s,
        "evals_to_first_feasible": result.evals_to_first_feasible,
        "time_to_5pct_s": None,
        "evals_to_5pct": None,
        "time_to_10pct_s": None,
        "evals_to_10pct": None,
        "time_to_25pct_s": None,
        "evals_to_25pct": None,
        "time_to_50pct_s": None,
        "evals_to_50pct": None,
        "time_to_ga_median_s": None,
        "evals_to_ga_median": None,
        "iterations_or_generations": _iteration_or_generation(result),
        "final_temperature": result.extra.get("final_temperature"),
        "reheats": result.extra.get("reheats"),
        "student_score": float(sum(normalized.get(term, 0.0) for term in ("S1", "S2", "S5", "S7"))),
        "teacher_score": float(sum(normalized.get(term, 0.0) for term in ("S3", "S6"))),
        "verified": bool(result.feasible if verified is None else verified),
        "stress": bool(spec.stress),
        "solver_code_hash": solver_code_hash,
        "params_json": _json(result.params),
    }
    for index, term in enumerate(SOFT_TERMS, start=1):
        row[f"s{index}"] = float(normalized.get(term, 0.0))
        row[f"w{index}"] = float(weighted.get(term, 0.0))
    return {column: row.get(column, "") for column in RESULT_COLUMNS}


def repair_row_from_result(
    scenario: ScenarioSpec,
    strategy: str,
    result: Any,
    *,
    problem: Any,
    run_id: str,
) -> dict[str, Any]:
    """Build one ``repair_results.csv`` row for an E9 scenario strategy."""

    disruption = result.disruption
    config = problem.config
    scope = _scope(disruption.slots, config.total_slots, config.slots_per_day)
    return {
        "scenario": int(scenario.scenario),
        "scenario_seed": int(scenario.scenario_seed),
        "kind": disruption.kind,
        "scope": scope,
        "entity_id": disruption.entity_id,
        "n_slots": len(disruption.slots),
        "strategy": strategy,
        "status": result.status,
        "level_reached": int(result.level_reached),
        "affected_events": _json(list(result.affected_events)),
        "moved_count": int(result.moved_count),
        "neighbourhood_size": int(result.neighbourhood_size),
        "moved_fraction": float(result.moved_fraction),
        "perturbation": float(result.perturbation),
        "soft_before": float(result.soft_before),
        "soft_after": float(result.soft_after) if result.soft_after is not None else None,
        "delta_soft": float(result.delta_soft) if result.delta_soft is not None else None,
        "repair_cost": float(result.repair_cost) if result.repair_cost is not None else None,
        "feasible": bool(result.feasible),
        "runtime_s": float(result.runtime_s),
        "evaluations": int(result.evaluations),
        "deterministic": bool(result.deterministic),
        "run_id": run_id,
    }


def _append(path: Path, columns: Sequence[str], row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in columns})
        handle.flush()
        os.fsync(handle.fileno())


def append_result(path: Path, row: dict[str, Any]) -> None:
    _append(path, RESULT_COLUMNS, row)


def append_repair_result(path: Path, row: dict[str, Any]) -> None:
    _append(path, REPAIR_COLUMNS, row)


def append_failure(path: Path, row: dict[str, Any]) -> None:
    _append(path, FAILURE_COLUMNS, row)


def _read_rows(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return []
    reader = csv.reader(lines)
    header = next(reader, None)
    if not header:
        return []
    rows: list[dict[str, str]] = []
    for parsed in reader:
        if len(parsed) != len(header):
            # A truncated final row from a power loss is ignored; the task will
            # be re-run by the resume check because its row is missing.
            continue
        rows.append(dict(zip(header, parsed)))
    order = [column for column in columns if column in header]
    return [{column: row.get(column, "") for column in order} for row in rows]


def load_results(path: Path) -> pd.DataFrame:
    rows = _read_rows(path, RESULT_COLUMNS)
    frame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    for column in RESULT_COLUMNS:
        if column in _NON_NUMERIC_RESULT_COLUMNS:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in _BOOLEAN_RESULT_COLUMNS:
        if column in frame:
            frame[column] = frame[column].map(
                lambda value: str(value).strip().lower() in {"true", "1"}
            )
    return frame


def load_repair_results(path: Path) -> pd.DataFrame:
    rows = _read_rows(path, REPAIR_COLUMNS)
    frame = pd.DataFrame(rows, columns=list(REPAIR_COLUMNS))
    for column in REPAIR_COLUMNS:
        if column in _NON_NUMERIC_REPAIR_COLUMNS or column in _BOOLEAN_REPAIR_COLUMNS:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in _BOOLEAN_REPAIR_COLUMNS:
        if column in frame:
            frame[column] = frame[column].map(
                lambda value: str(value).strip().lower() in {"true", "1"}
            )
    return frame


def load_failures(path: Path) -> pd.DataFrame:
    rows = _read_rows(path, FAILURE_COLUMNS)
    return pd.DataFrame(rows, columns=list(FAILURE_COLUMNS))


def write_results(path: Path, frame: pd.DataFrame) -> None:
    """Atomically rewrite ``results.csv`` after derived-column updates."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    frame.reindex(columns=list(RESULT_COLUMNS)).to_csv(temp, index=False)
    os.replace(temp, path)


def mark_verified(path: Path, run_ids: Iterable[str]) -> None:
    """Set ``verified=True`` for the supplied run ids and rewrite the CSV."""

    frame = load_results(path)
    if frame.empty:
        return
    wanted = set(run_ids)
    frame.loc[frame["run_id"].isin(wanted), "verified"] = True
    write_results(path, frame)


__all__ = [
    "FAILURE_COLUMNS",
    "REPAIR_COLUMNS",
    "RESULT_COLUMNS",
    "SCALES",
    "SOFT_TERMS",
    "append_failure",
    "append_repair_result",
    "append_result",
    "load_failures",
    "load_repair_results",
    "load_results",
    "mark_verified",
    "repair_row_from_result",
    "row_from_result",
    "write_results",
]
