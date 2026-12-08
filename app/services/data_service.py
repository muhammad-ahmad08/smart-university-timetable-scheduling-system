"""Data-page service: safe upload handling, sample loading and summary tables.

Nothing here imports Streamlit.  The page only renders the values returned by
these functions, which keeps upload safety, validation and summarisation fully
unit-testable.
"""

from __future__ import annotations

import csv
import io
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from timetabler.data import (
    Dataset,
    ValidationReport,
    generate_base_dataset,
    load_dataset,
    scale_dataset,
    validate_dataset,
)
from timetabler.model import EmptyDomainError, Problem, build_problem, problem_stats

from app.config import (
    DATASET_FILES,
    SAMPLE_IDS,
    UPLOAD_MAX_BYTES,
    ZIP_MAX_UNCOMPRESSED_BYTES,
    sample_path,
)

SAMPLE_DATASETS = {sample_id: str(sample_path(sample_id)) for sample_id in SAMPLE_IDS}
_ALLOWED = set(DATASET_FILES)


@dataclass(frozen=True)
class LoadOutcome:
    dataset: Dataset | None
    report: ValidationReport | None
    ignored_files: list[str]
    error: str | None


def _outcome(dataset: Dataset | None, report: ValidationReport | None, ignored: list[str] | None = None, error: str | None = None) -> LoadOutcome:
    return LoadOutcome(dataset, report, list(ignored or []), error)


def load_sample(sample_id: str) -> LoadOutcome:
    """Load a committed sample; fall back to the deterministic generator."""

    if sample_id not in SAMPLE_IDS:
        return _outcome(None, None, error=f"unknown sample dataset {sample_id!r}")
    path = sample_path(sample_id)
    if path.is_dir():
        dataset, report = load_dataset(path)
        return _outcome(dataset, report)
    try:
        base = generate_base_dataset(seed=42)
        dataset = base if sample_id == "base" else scale_dataset(base, 0.5 if sample_id == "scaled_50" else 1.5, seed=42)
        report = validate_dataset(dataset)
        return _outcome(dataset, report)
    except Exception as exc:  # pragma: no cover - defensive
        return _outcome(None, None, error=f"could not load sample {sample_id!r}: {exc}")


def load_uploads(
    files: dict[str, bytes],
    *,
    max_total_bytes: int = UPLOAD_MAX_BYTES,
) -> LoadOutcome:
    """Load uploaded CSV files after whitelist and size checks."""

    total = sum(len(data) for data in files.values())
    if total > max_total_bytes:
        return _outcome(None, None, error=f"upload is {total} bytes; the limit is {max_total_bytes}")
    payload: dict[str, bytes] = {}
    ignored: list[str] = []
    for name, data in files.items():
        basename = Path(name).name
        if basename in _ALLOWED:
            if basename in payload:
                return _outcome(None, None, ignored, error=f"multiple uploaded files resolve to {basename!r}")
            payload[basename] = data
        else:
            ignored.append(name)
    if not payload:
        return _outcome(None, None, ignored, error="no recognised dataset files were uploaded")
    return _load_payload(payload, ignored)


def load_zip(data: bytes, *, max_uncompressed_bytes: int = ZIP_MAX_UNCOMPRESSED_BYTES) -> LoadOutcome:
    """Read a ZIP bundle through the whitelist without extracting untrusted paths."""

    if len(data) > UPLOAD_MAX_BYTES:
        return _outcome(None, None, error=f"ZIP upload is {len(data)} bytes; the limit is {UPLOAD_MAX_BYTES}")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            payload: dict[str, bytes] = {}
            ignored: list[str] = []
            total = 0
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if info.flag_bits & 0x1:
                    return _outcome(None, None, error="encrypted ZIP members are not supported")
                basename = Path(info.filename).name
                if basename not in _ALLOWED:
                    ignored.append(info.filename)
                    continue
                if basename in payload:
                    return _outcome(None, None, ignored, error=f"ZIP contains duplicate dataset basename {basename!r}")
                # Never trust the central-directory size: enforce the cap while reading.
                chunks = []
                with archive.open(info) as handle:
                    while True:
                        read_limit = min(1024 * 1024, max_uncompressed_bytes - total + 1)
                        chunk = handle.read(read_limit)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_uncompressed_bytes:
                            return _outcome(None, None, ignored, error=f"uncompressed ZIP exceeds {max_uncompressed_bytes} bytes")
                        chunks.append(chunk)
                payload[basename] = b"".join(chunks)
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        return _outcome(None, None, error=f"could not read ZIP: {exc}")
    if not payload:
        return _outcome(None, None, ignored, error="the ZIP contained no recognised dataset files")
    return _load_payload(payload, ignored)


def _load_payload(payload: dict[str, bytes], ignored: list[str]) -> LoadOutcome:
    temp_dir = Path(tempfile.mkdtemp(prefix="timetabler-upload-"))
    try:
        for name, data in payload.items():
            (temp_dir / name).write_bytes(data)
        dataset, report = load_dataset(temp_dir)
        return _outcome(dataset, report, ignored)
    except Exception as exc:
        return _outcome(None, None, ignored, error=f"could not load the uploaded bundle: {exc}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def summary_card(dataset: Dataset, report: ValidationReport | None, problem: Problem | None) -> dict[str, Any]:
    """Return the counts and utilisation shown on the Data page."""

    stats = dict(report.stats) if report else {}
    lecture_rooms = sum(1 for room in dataset.rooms.values() if room.type == "lecture")
    lab_rooms = sum(1 for room in dataset.rooms.values() if room.type == "lab")
    summary: dict[str, Any] = {
        "courses": len(dataset.courses),
        "sections": len(dataset.sections),
        "teachers": len(dataset.teachers),
        "rooms": len(dataset.rooms),
        "lecture_rooms": lecture_rooms,
        "lab_rooms": lab_rooms,
        "offerings": len(dataset.offerings),
        "events": len(problem.events) if problem is not None else None,
        "total_slots": dataset.config.total_slots,
        "teacher_demand_slots": stats.get("teacher_demand_slots"),
        "teacher_available_slots": stats.get("teacher_available_slots"),
        "overall_utilization": stats.get("overall_utilization"),
        "lecture_utilization": stats.get("lecture_utilization"),
        "lab_utilization": stats.get("lab_utilization"),
        "search_space_log10": None,
        "search_space_label": None,
        "explanations": [],
    }
    if problem is not None:
        info = problem_stats(problem)
        summary["search_space_log10"] = info["log10_search_space"]
        summary["search_space_label"] = f"~10^{info['log10_search_space']:.1f}"
        summary["domain_min"] = info["domain_min"]
        summary["domain_mean"] = info["domain_mean"]
        summary["shared_elective_events"] = info["shared_elective_events"]
        summary["three_slot_lab_events"] = info["three_slot_lab_events"]
    return summary


def build_problem_safe(dataset: Dataset) -> tuple[Problem | None, list[dict[str, Any]], str | None]:
    """Build a problem, converting infeasibility into display rows."""

    try:
        return build_problem(dataset), [], None
    except EmptyDomainError as exc:
        rows = [
            {
                "event_id": explanation.event_id,
                "remaining": explanation.remaining,
                "removed_by": dict(explanation.removed_by),
            }
            for explanation in exc.explanations
        ]
        return None, rows, str(exc)
    except Exception as exc:
        return None, [], str(exc)


def issues_dataframe(report: ValidationReport | None) -> pd.DataFrame:
    """Return validation issues in the fixed Data-page table schema."""
    columns = ["level", "code", "file", "row", "field", "entity_id", "message", "suggested_fix"]
    if report is None:
        return pd.DataFrame(columns=columns)
    rows = [
        {
            "level": issue.level,
            "code": issue.code,
            "file": issue.file,
            "row": issue.row,
            "field": issue.field,
            "entity_id": issue.entity_id,
            "message": issue.message,
            "suggested_fix": issue.suggested_fix,
        }
        for issue in report.issues
    ]
    return pd.DataFrame(rows, columns=columns)


def report_to_csv(report: ValidationReport | None) -> str:
    """Serialize the validation table as a downloadable CSV string."""
    frame = issues_dataframe(report)
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


def teacher_load_table(dataset: Dataset) -> pd.DataFrame:
    """Per-teacher demanded/available slots, matching the loader's overload check."""

    demanded: dict[str, int] = {teacher_id: 0 for teacher_id in dataset.teachers}
    for offering in dataset.offerings:
        demanded[offering.teacher_id] = demanded.get(offering.teacher_id, 0) + dataset.courses[offering.course_id].weekly_contact_slots
    total_slots = dataset.config.total_slots
    rows = []
    for teacher_id in sorted(dataset.teachers):
        teacher = dataset.teachers[teacher_id]
        available = sum(
            1 for slot in range(total_slots) if dataset.status_for(teacher_id, slot) != "blocked"
        )
        need = demanded.get(teacher_id, 0)
        rows.append(
            {
                "teacher_id": teacher_id,
                "name": teacher.name,
                "rank": teacher.rank,
                "employment": teacher.employment,
                "demanded": need,
                "available": available,
                "ratio": (need / available) if available else float("inf"),
                "max_weekly": teacher.max_weekly_slots,
            }
        )
    return pd.DataFrame(rows)


def override_allowed(dataset: Dataset | None, report: ValidationReport | None, problem: Problem | None) -> bool:
    """Return whether an experiment-only validation override can be offered."""
    return dataset is not None and report is not None and problem is not None


__all__ = [
    "LoadOutcome",
    "SAMPLE_DATASETS",
    "build_problem_safe",
    "issues_dataframe",
    "load_sample",
    "load_uploads",
    "load_zip",
    "override_allowed",
    "report_to_csv",
    "summary_card",
    "teacher_load_table",
]
