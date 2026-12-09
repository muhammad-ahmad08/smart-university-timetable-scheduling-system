"""Authoritative JSON run registry shared by the GUI and Spec 7 experiments.

Files are the only storage: JSON records are small, easy to inspect and safe
to reload without pickle.  Placements are stored as ids rather than integer
indices so a record stays meaningful across processes and can be validated
against the problem that is re-opened.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

from timetabler.data import Dataset, export_dataset
from timetabler.model import Problem, Solution, verify
from timetabler.solvers import SolveResult, history_sample

LOGGER = logging.getLogger(__name__)
HISTORY_LIMIT = 2000
DEFAULT_RUNS_DIR = Path("runs")
DATASET_SCALES = {"base": 1.0, "scaled_50": 0.5, "scaled_150": 1.5}


@dataclass(frozen=True)
class RunRecord:
    """One immutable, re-openable run record (Spec 6 §10.1)."""

    run_id: str
    created_at: str
    source: Literal["gui", "experiment", "repair"]
    algorithm: str
    dataset_id: str
    dataset_scale: float | None
    dataset_fingerprint: str
    seed: int
    params: dict
    weights_profile: str
    weights: dict[str, float]
    hard_weight: float
    environment: dict
    metrics: dict
    placements: list[list]
    history_file: str | None
    verification: dict
    extra: dict


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy/scalar containers into JSON-safe values."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _canonical_dataset(dataset: Dataset) -> dict[str, Any]:
    """Build a deterministic payload; never rely on dict insertion order."""

    return {
        "config": dataset.config.model_dump(mode="json"),
        "courses": [dataset.courses[key].model_dump(mode="json") for key in sorted(dataset.courses)],
        "sections": [dataset.sections[key].model_dump(mode="json") for key in sorted(dataset.sections)],
        "teachers": [dataset.teachers[key].model_dump(mode="json") for key in sorted(dataset.teachers)],
        "rooms": [dataset.rooms[key].model_dump(mode="json") for key in sorted(dataset.rooms)],
        "availability": [
            [teacher_id, int(slot), getattr(status, "value", status)]
            for (teacher_id, slot), status in sorted(dataset.availability.items())
        ],
        "offerings": [
            dataset.offerings[i].model_dump(mode="json")
            for i in sorted(range(len(dataset.offerings)), key=lambda idx: dataset.offerings[idx].offering_id)
        ],
        "student_demands": [
            demand.model_dump(mode="json")
            for demand in sorted(dataset.student_demands, key=lambda item: item.demand_id)
        ],
    }


def dataset_fingerprint(dataset: Dataset) -> str:
    """Stable sha256 of the canonical dataset JSON, weights included."""

    payload = json.dumps(_canonical_dataset(dataset), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def problem_dataset(problem: Problem) -> Dataset:
    """Return a dataset whose config is the problem's config (weights included)."""

    if problem.dataset.config == problem.config:
        return problem.dataset
    return problem.dataset.model_copy(update={"config": problem.config})


def _environment() -> dict[str, Any]:
    versions: dict[str, Any] = {"python": _python_version()}
    for name in ("numpy", "pandas", "streamlit", "plotly", "matplotlib"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"versions": versions, "git_commit": _git_commit()}


def _python_version() -> str:
    import platform

    return platform.python_version()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _placements(problem: Problem, solution: Solution) -> list[list[Any]]:
    return [
        [event.event_id, int(solution.placements[idx][0]), problem.room_ids[solution.placements[idx][1]]]
        for idx, event in enumerate(problem.events)
    ]


def _verification_dict(problem: Problem, solution: Solution) -> dict:
    report = verify(problem, solution)
    return {"is_feasible": bool(report.is_feasible), "hard_violations": int(report.hard_violations)}


def _make_run_id(algorithm: str, seed: int, fingerprint: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = hashlib.sha256(f"{stamp}:{algorithm}:{seed}:{fingerprint}:{uuid.uuid4().hex}".encode()).hexdigest()[:6]
    return f"{stamp}-{algorithm}-s{seed}-{suffix}"


def _dataset_scale(dataset_id: str) -> float | None:
    return DATASET_SCALES.get(dataset_id)


def _write_json_atomic(path: Path, payload: dict) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink(missing_ok=True)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    try:
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _json_safe(row.get(key, "")) for key in columns})
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink(missing_ok=True)


def _write_record(record: RunRecord, history: list[dict[str, float]], runs_dir: Path) -> Path:
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{record.run_id}.json"
    _write_json_atomic(path, asdict(record))
    if record.history_file:
        _write_history(runs_dir / record.history_file, history)
    return path


def save_run(
    problem: Problem,
    result: SolveResult,
    *,
    source: str,
    dataset_id: str,
    weights_profile: str,
    runs_dir: Path | None = None,
    run_id: str | None = None,
    extra: dict | None = None,
) -> RunRecord:
    """Persist a finished GA/SA run and return its record.

    ``run_id`` and ``extra`` are additive Spec 7 hooks: experiments need
    deterministic ids for resume and metadata that is not part of the solver's
    own ``result.extra``.  Omitting both keeps the original Spec 6 behaviour.
    """

    runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    run_problem = problem
    snapshot = problem_dataset(run_problem)
    fingerprint = dataset_fingerprint(snapshot)
    history = history_sample(list(result.history), HISTORY_LIMIT)
    run_id = run_id or _make_run_id(result.algorithm, result.seed, fingerprint)
    merged_extra = _json_safe(result.extra)
    if extra:
        merged_extra.update(_json_safe(extra))
    record = RunRecord(
        run_id=run_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source=source,  # type: ignore[arg-type]
        algorithm=result.algorithm,
        dataset_id=dataset_id,
        dataset_scale=_dataset_scale(dataset_id),
        dataset_fingerprint=fingerprint,
        seed=int(result.seed),
        params=_json_safe(result.params),
        weights_profile=weights_profile,
        weights=_json_safe(dict(run_problem.config.weights)),
        hard_weight=float(run_problem.config.hard_weight),
        environment=_environment(),
        metrics=_solver_metrics(result),
        placements=_placements(run_problem, result.best_solution),
        history_file=f"{run_id}.history.csv",
        verification={
            "is_feasible": bool(result.verification.is_feasible),
            "hard_violations": int(result.verification.hard_violations),
        },
        extra=merged_extra,
    )
    save_dataset_snapshot(snapshot, runs_dir=runs_dir)
    _write_record(record, history, runs_dir)
    return record


def _solver_metrics(result: SolveResult) -> dict[str, Any]:
    best = result.best_cost
    return {
        "hard_violations": int(best.hard_violations),
        "hard_by_type": _json_safe(best.hard_by_type),
        "soft_total": float(sum(best.soft_weighted.values())),
        "soft_raw": _json_safe(best.soft_raw),
        "soft_normalized": _json_safe(best.soft_normalized),
        "soft_weighted": _json_safe(best.soft_weighted),
        "total": float(best.total),
        "runtime_s": float(result.runtime_s),
        "evaluations": int(result.evaluations),
        "full_evaluations": int(result.full_evaluations),
        "delta_evaluations": int(result.delta_evaluations),
        "stop_reason": result.stop_reason,
        "feasible": bool(result.feasible),
        "time_to_first_feasible_s": result.time_to_first_feasible_s,
        "evals_to_first_feasible": result.evals_to_first_feasible,
        "deterministic": bool(result.deterministic),
    }


def save_repair_run(
    problem: Problem,
    result: Any,
    *,
    algorithm: str,
    dataset_id: str,
    weights_profile: str,
    source: str = "repair",
    runs_dir: Path | None = None,
    run_id: str | None = None,
    extra: dict | None = None,
) -> RunRecord:
    """Persist a Spec 5 repair/full-resolve result.

    ``RepairResult`` is deliberately not imported at module import time; this
    module only needs its documented fields, which keeps the registry usable by
    Spec 7 without a circular dependency.
    """

    if result.solution is None:
        raise ValueError("cannot save a repair run without a solution")
    runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    run_problem = result.new_problem if result.new_problem is not None else problem
    snapshot = problem_dataset(run_problem)
    fingerprint = dataset_fingerprint(snapshot)
    cost = result.cost_after if result.cost_after is not None else result.cost_before
    metrics = {
        "hard_violations": int(cost.hard_violations),
        "hard_by_type": _json_safe(cost.hard_by_type),
        "soft_total": float(sum(cost.soft_weighted.values())),
        "soft_raw": _json_safe(cost.soft_raw),
        "soft_normalized": _json_safe(cost.soft_normalized),
        "soft_weighted": _json_safe(cost.soft_weighted),
        "total": float(cost.total),
        "runtime_s": float(result.runtime_s),
        "evaluations": int(result.evaluations),
        "full_evaluations": int(result.full_evaluations),
        "delta_evaluations": int(result.delta_evaluations),
        "stop_reason": "repair",
        "feasible": bool(result.feasible),
        "time_to_first_feasible_s": None,
        "evals_to_first_feasible": None,
        "deterministic": bool(result.deterministic),
    }
    run_id = run_id or _make_run_id(algorithm, result.seed, fingerprint)
    repair_extra = _json_safe(
        {"status": result.status, "level": result.level_reached, "stats": result.stats, "warnings": result.warnings}
    )
    if extra:
        repair_extra.update(_json_safe(extra))
    record = RunRecord(
        run_id=run_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        source=source,  # type: ignore[arg-type]
        algorithm=algorithm,
        dataset_id=dataset_id,
        dataset_scale=_dataset_scale(dataset_id),
        dataset_fingerprint=fingerprint,
        seed=int(result.seed),
        params=_json_safe(result.params),
        weights_profile=weights_profile,
        weights=_json_safe(dict(run_problem.config.weights)),
        hard_weight=float(run_problem.config.hard_weight),
        environment=_environment(),
        metrics=metrics,
        placements=_placements(run_problem, result.solution),
        history_file=None,
        verification={
            "is_feasible": bool(result.feasible),
            "hard_violations": int(result.verification.hard_violations) if result.verification else int(cost.hard_violations),
        },
        extra=repair_extra,
    )
    save_dataset_snapshot(snapshot, runs_dir=runs_dir)
    _write_record(record, [], runs_dir)
    return record


def list_runs(runs_dir: Path | None = None, limit: int = 200) -> list[RunRecord]:
    """Return run records newest first; corrupt files are skipped with a warning."""

    runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    if not runs_dir.is_dir():
        return []
    records: list[RunRecord] = []
    for path in sorted(runs_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records.append(RunRecord(**payload))
        except (OSError, ValueError, TypeError) as exc:
            LOGGER.warning("skipping corrupt run record %s: %s", path, exc)
    records.sort(key=lambda record: (record.created_at, record.run_id), reverse=True)
    return records[:limit]


def load_run(run_id: str, problem: Problem, runs_dir: Path | None = None) -> tuple[RunRecord, Solution]:
    """Load one record and reconstruct its placement list against ``problem``."""

    runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    path = runs_dir / f"{run_id}.json"
    if not path.is_file():
        raise ValueError(f"unknown run id {run_id!r}")
    record = RunRecord(**json.loads(path.read_text(encoding="utf-8")))
    expected = dataset_fingerprint(problem_dataset(problem))
    if record.dataset_fingerprint != expected:
        raise ValueError(
            "run was created on a different dataset or weights; load the stored snapshot instead"
        )
    placements: list[tuple[int, int] | None] = [None] * len(problem.events)
    seen: set[str] = set()
    for item in record.placements:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"malformed placement in run {run_id!r}: {item!r}")
        event_id, start, room_id = item
        if event_id not in problem.event_index:
            raise ValueError(f"unknown event id {event_id!r} in run {run_id!r}")
        if room_id not in problem.room_index:
            raise ValueError(f"unknown room id {room_id!r} in run {run_id!r}")
        placements[problem.event_index[event_id]] = (int(start), problem.room_index[room_id])
        seen.add(event_id)
    missing = [event.event_id for event in problem.events if event.event_id not in seen]
    if missing:
        raise ValueError(f"run {run_id!r} is missing {len(missing)} event(s), e.g. {missing[0]}")
    return record, Solution([placement for placement in placements if placement is not None])


def save_dataset_snapshot(dataset: Dataset, runs_dir: Path | None = None) -> Path:
    """Content-addressed dataset snapshot so any run can be re-opened."""

    runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    fingerprint = dataset_fingerprint(dataset)
    target = runs_dir / "datasets" / fingerprint
    if target.is_dir():
        return target
    runs_dir.mkdir(parents=True, exist_ok=True)
    temp = runs_dir / "datasets" / f".{fingerprint}-{uuid.uuid4().hex}.tmp"
    try:
        export_dataset(dataset, temp, description=f"Snapshot {fingerprint[:12]}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return target
        os.replace(temp, target)
    finally:
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
    return target


__all__ = [
    "RunRecord",
    "dataset_fingerprint",
    "problem_dataset",
    "save_run",
    "save_repair_run",
    "list_runs",
    "load_run",
    "save_dataset_snapshot",
]
