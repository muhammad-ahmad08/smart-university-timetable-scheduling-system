"""Reproducibility manifest for a Spec 7 experiment pass."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Sequence

from .datasets import REPO_ROOT, dataset
from .registry import dataset_fingerprint

SOLVER_DIRS = ("model", "constraints", "solvers", "repair")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def solver_code_hash() -> str:
    """SHA-256 over every solver source file, including its relative path."""

    digest = hashlib.sha256()
    for directory in SOLVER_DIRS:
        root = REPO_ROOT / "timetabler" / directory
        for path in sorted(root.rglob("*.py")):
            relative = path.relative_to(REPO_ROOT).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def git_info() -> dict[str, Any]:
    """Return commit hash and dirty flag without failing outside a checkout."""

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit or None, "git_dirty": dirty}


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "scipy", "matplotlib"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def machine_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_model(),
        "cpu_count": os.cpu_count(),
    }


def dataset_info(dataset_ids: Sequence[str]) -> dict[str, Any]:
    """Fingerprints plus event/config facts for the manifest and T0."""

    info: dict[str, Any] = {}
    for dataset_id in dataset_ids:
        current = dataset(dataset_id)
        from timetabler.model import build_problem, problem_stats

        problem = build_problem(current)
        info[dataset_id] = {
            "fingerprint": dataset_fingerprint(current),
            "courses": len(current.courses),
            "sections": len(current.sections),
            "teachers": len(current.teachers),
            "rooms": len(current.rooms),
            "offerings": len(current.offerings),
            "events": len(problem.events),
            "stats": problem_stats(problem),
        }
    return info


def config_flags() -> dict[str, Any]:
    """TimetableConfig flags and weights that affect every result."""

    base = dataset("base")
    config = base.config
    return {
        "friday_break_is_hard": bool(config.friday_break_is_hard),
        "friday_break_slots": list(config.friday_break_slots),
        "reserved_blocks": list(config.reserved_blocks),
        "weights": dict(config.weights),
        "hard_weight": float(config.hard_weight),
        "days": list(config.days),
        "slots_per_day": int(config.slots_per_day),
    }


def calibration_warning(ratio: float, threshold: float = 0.8) -> str | None:
    if ratio < threshold:
        return (
            f"parallel evaluations per second are {ratio:.2f}x serial; "
            "reduce --workers before the headline pass"
        )
    return None


def _calibrate_task(args: tuple[str, float, int]) -> float:
    from timetabler.model import build_problem
    from timetabler.solvers import solve_sa

    dataset_id, seconds, seed = args
    problem = build_problem(dataset(dataset_id))
    params = {
        "time_budget_s": float(seconds),
        "max_evaluations": None,
        "max_iterations": None,
        "stagnation_steps": None,
    }
    result = solve_sa(problem, params, seed)
    return float(result.evaluations) / max(float(result.runtime_s), 1e-9)


def calibrate_machine(
    workers: int,
    *,
    dataset_id: str = "base",
    seconds: float = 3.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure SA throughput serially and with the planned worker count."""

    serial = _calibrate_task((dataset_id, seconds, seed))
    count = max(1, int(workers))
    context_start = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=count, mp_context=context_start) as pool:
        parallel_values = list(
            pool.map(_calibrate_task, [(dataset_id, seconds, seed + index) for index in range(count)])
        )
    parallel = sum(parallel_values) / len(parallel_values)
    ratio = parallel / serial if serial > 0 else 0.0
    return {
        "workers": count,
        "seconds": float(seconds),
        "serial_evals_per_s": serial,
        "parallel_evals_per_s": parallel,
        "ratio": ratio,
        "warning": calibration_warning(ratio),
    }


def build_manifest(
    *,
    workers: int,
    budgets: dict[str, Any],
    seeds: Sequence[int],
    suite: str,
    dataset_ids: Sequence[str],
    run_counts: dict[str, int] | None = None,
    calibration: dict[str, Any] | None = None,
    command: str | None = None,
) -> dict[str, Any]:
    """Assemble the manifest written before/after an experiment pass."""

    payload = {
        "created_at": _utc_now(),
        "command": command,
        "suite": suite,
        "workers": int(workers),
        "budgets": dict(budgets),
        "seeds": list(seeds),
        **git_info(),
        "solver_code_hash": solver_code_hash(),
        "dependencies": dependency_versions(),
        "machine": machine_info(),
        "datasets": dataset_info(dataset_ids),
        "config": config_flags(),
        "calibration": calibration,
        "run_counts": dict(run_counts or {}),
        "history": [],
    }
    return payload


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Write atomically, merging partial-pass metadata with the existing file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(manifest)
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        payload["datasets"] = {**previous.get("datasets", {}), **payload.get("datasets", {})}

        def union_mapping_values(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
            merged: dict[str, Any] = {}
            for key in sorted(set(left) | set(right)):
                values: list[Any] = []
                for value in (left.get(key), right.get(key)):
                    if value is None:
                        continue
                    values.extend(value if isinstance(value, list) else [value])
                unique = list(dict.fromkeys(values))
                merged[key] = unique[0] if len(unique) == 1 else unique
            return merged

        payload["budgets"] = union_mapping_values(
            previous.get("budgets", {}), payload.get("budgets", {})
        )
        counts = dict(previous.get("run_counts", {}))
        for key, value in payload.get("run_counts", {}).items():
            old = counts.get(key)
            if isinstance(old, (int, float)) and isinstance(value, (int, float)):
                counts[key] = max(old, value)
            else:
                counts[key] = value
        payload["run_counts"] = counts

        suites = set(previous.get("suites", []))
        suites.update(payload.get("suites", []))
        for value in (previous.get("suite"), payload.get("suite")):
            if value:
                suites.update(part.strip() for part in str(value).split(",") if part.strip())
        payload["suites"] = sorted(suites)
        payload["suite"] = "all" if "all" in suites else ",".join(sorted(suites))

        history = list(previous.get("history", []))

        def invocation_entry(source: dict[str, Any]) -> dict[str, Any]:
            return {
                "created_at": source.get("created_at"),
                "suite": source.get("suite"),
                "suites": source.get("suites") or [source.get("suite")],
                "command": source.get("command"),
                "solver_code_hash": source.get("solver_code_hash"),
                "git_commit": source.get("git_commit"),
                "run_counts": source.get("run_counts"),
                "budgets": source.get("budgets"),
                "dataset_fingerprints": {
                    key: value.get("fingerprint")
                    for key, value in (source.get("datasets") or {}).items()
                    if isinstance(value, dict) and value.get("fingerprint")
                },
            }

        for source in (previous, manifest):
            if source:
                entry = invocation_entry(source)
                if entry.get("git_commit") and entry not in history:
                    history.append(entry)
        payload["history"] = history
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


__all__ = [
    "SOLVER_DIRS",
    "build_manifest",
    "calibrate_machine",
    "calibration_warning",
    "config_flags",
    "dataset_info",
    "dependency_versions",
    "git_info",
    "machine_info",
    "solver_code_hash",
    "write_manifest",
]
