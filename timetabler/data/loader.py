"""Multi-pass CSV/ZIP loader and validator for timetable datasets.

The loader is deliberately forgiving about *formatting* (case, whitespace,
semicolon lists) but strict about *meaning*: every structural, referential and
mathematical problem is reported in a single pass so the GUI can show the user
everything that must be fixed before a solve is attempted.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from .schemas import (
    Course,
    Dataset,
    Offering,
    Room,
    Section,
    StudentDemand,
    Teacher,
    TimetableConfig,
    ValidationIssue,
    ValidationReport,
)

REQUIRED_FILES: tuple[str, ...] = (
    "courses.csv",
    "sections.csv",
    "teachers.csv",
    "rooms.csv",
    "offerings.csv",
)
OPTIONAL_FILES: tuple[str, ...] = ("teacher_availability.csv", "student_demands.csv")
ALL_DATA_FILES: tuple[str, ...] = (*REQUIRED_FILES, *OPTIONAL_FILES)

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "courses.csv": ("course_id", "title", "credit_hours", "type"),
    "sections.csv": ("section_id", "program", "semester", "size"),
    "teachers.csv": ("teacher_id", "name"),
    "rooms.csv": ("room_id", "type", "capacity"),
    "offerings.csv": ("offering_id", "course_id", "section_ids", "teacher_id"),
    "teacher_availability.csv": ("teacher_id", "day", "slot", "status"),
    "student_demands.csv": ("demand_id", "section_id", "rule_type"),
}


# ---------------------------------------------------------------------------
# Small parsing / normalisation helpers
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _parse_int(value: str, *, default: int | None = None) -> int | None:
    text = value.strip()
    if not text:
        return default
    return int(float(text))


def _parse_float(value: str, *, default: float | None = None) -> float | None:
    text = value.strip()
    if not text:
        return default
    return float(text)


def _parse_bool(value: str) -> bool:
    text = value.strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "no", "n", "f", ""}:
        return False
    raise ValueError(f"cannot interpret {value!r} as a boolean")


def _parse_list(value: str) -> list[str]:
    text = value.strip()
    if not text:
        return []
    separator = ";" if ";" in text else ","
    return [part.strip() for part in text.split(separator) if part.strip()]


def _parse_int_list(value: str) -> list[int]:
    text = value.strip()
    if not text:
        return []
    for separator in (";", ","):
        text = text.replace(separator, " ")
    return [int(float(part)) for part in text.split() if part]


def _enum(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def _normalise_course_type(value: str) -> str | None:
    normalised = _enum(value)
    if normalised in {"lecture", "theory", "class"}:
        return "lecture"
    if normalised in {"lab", "laboratory", "practical"}:
        return "lab"
    return None


def _normalise_room_type(value: str) -> str | None:
    normalised = _enum(value)
    if normalised in {"lecture", "theory", "class"}:
        return "lecture"
    if normalised in {"lab", "laboratory", "practical"}:
        return "lab"
    return None


def _normalise_rank(value: str) -> str | None:
    normalised = _enum(value)
    if normalised in {"junior", "senior"}:
        return normalised
    return None


def _normalise_employment(value: str) -> str | None:
    normalised = _enum(value)
    if normalised in {"full_time", "fulltime", "full"}:
        return "full_time"
    if normalised in {"part_time", "parttime", "part"}:
        return "part_time"
    return None


def _normalise_availability(value: str) -> str | None:
    normalised = _enum(value)
    if normalised in {"blocked", "unavailable", "busy"}:
        return "blocked"
    if normalised in {"available", "free", "open"}:
        return "available"
    if normalised in {"preferred", "prefer", "preference"}:
        return "preferred"
    if normalised in {"avoid", "avoided"}:
        return "avoid"
    return None


def _normalise_demand_rule(value: str) -> str | None:
    normalised = _enum(value)
    if normalised in {"no_first_slot", "no_first"}:
        return "no_first_slot"
    if normalised in {"no_last_slot", "no_last"}:
        return "no_last_slot"
    if normalised == "free_day":
        return "free_day"
    return None


def _issue(
    level: str,
    code: str,
    file: str,
    *,
    row: int | None = None,
    field: str | None = None,
    entity_id: str | None = None,
    message: str,
    suggested_fix: str = "",
) -> ValidationIssue:
    return ValidationIssue(
        level=level,  # type: ignore[arg-type]
        code=code,
        file=file,
        row=row,
        field=field,
        entity_id=entity_id,
        message=message,
        suggested_fix=suggested_fix,
    )


def _normalisation_info(
    issues: list[ValidationIssue],
    *,
    file: str,
    row: int,
    field: str,
    original: str,
    normalised: str,
    entity_id: str | None = None,
) -> None:
    if original.strip() and original.strip() != normalised:
        issues.append(
            _issue(
                "INFO",
                "I_NORMALIZED",
                file,
                row=row,
                field=field,
                entity_id=entity_id,
                message=f"normalised {field} {original!r} to {normalised!r}",
                suggested_fix="No action needed; the value was cleaned automatically.",
            )
        )


# ---------------------------------------------------------------------------
# File ingestion
# ---------------------------------------------------------------------------


def _read_source(source: Path) -> dict[str, bytes]:
    """Return a mapping of basename -> raw bytes for a directory or ZIP source."""

    if source.is_dir():
        payload: dict[str, bytes] = {}
        for name in ("config.json", *ALL_DATA_FILES):
            path = source / name
            if path.is_file():
                payload[name] = path.read_bytes()
        return payload

    if source.is_file() and source.suffix.lower() == ".zip":
        payload = {}
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                basename = Path(info.filename).name
                if basename == "config.json" or basename in ALL_DATA_FILES:
                    payload[basename] = archive.read(info)
        return payload

    raise ValueError(f"{source} is neither a dataset directory nor a .zip archive")


def _read_csv(data: bytes) -> pd.DataFrame:
    if isinstance(data, str):  # pragma: no cover - defensive
        data = data.encode("utf-8")
    frame = pd.read_csv(
        io.BytesIO(data),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame.reset_index(drop=True)


def _load_config(
    payload: bytes | None,
) -> tuple[TimetableConfig, list[ValidationIssue]]:
    if payload is None:
        return TimetableConfig(), [
            _issue(
                "ERROR",
                "E_MISSING_FILE",
                "config.json",
                message="config.json is missing",
                suggested_fix="Add a config.json matching the TimetableConfig schema.",
            )
        ]
    try:
        decoded = json.loads(payload.decode("utf-8-sig"))
        return TimetableConfig.model_validate(decoded), []
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError, ValueError) as exc:
        return TimetableConfig(), [
            _issue(
                "ERROR",
                "E_INVALID_CONFIG",
                "config.json",
                message=f"invalid config.json: {exc}",
                suggested_fix="Fix config.json so that it matches the TimetableConfig schema.",
            )
        ]


def _check_columns(
    frame: pd.DataFrame, file: str, issues: list[ValidationIssue]
) -> bool:
    missing = [column for column in REQUIRED_COLUMNS[file] if column not in frame.columns]
    if missing:
        issues.append(
            _issue(
                "ERROR",
                "E_MISSING_COLUMN",
                file,
                field=", ".join(missing),
                message=f"missing required column(s): {', '.join(missing)}",
                suggested_fix="Add the missing columns to the CSV header.",
            )
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------


def _build_courses(
    frame: pd.DataFrame, issues: list[ValidationIssue]
) -> tuple[dict[str, Course], dict[str, int]]:
    courses: dict[str, Course] = {}
    rows: dict[str, int] = {}
    for index, raw in frame.iterrows():
        row = int(index) + 2
        course_id = _text(raw.get("course_id"))
        if not course_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "courses.csv",
                    row=row,
                    field="course_id",
                    message="course_id is empty",
                    suggested_fix="Provide a unique course id.",
                )
            )
            continue
        if course_id in courses:
            issues.append(
                _issue(
                    "ERROR",
                    "E_DUPLICATE_ID",
                    "courses.csv",
                    row=row,
                    field="course_id",
                    entity_id=course_id,
                    message=f"duplicate course_id {course_id!r}",
                    suggested_fix="Make every course_id unique.",
                )
            )
            continue

        try:
            credit_hours = _parse_int(_text(raw.get("credit_hours")))
        except ValueError:
            credit_hours = None
        if credit_hours is None or not 1 <= credit_hours <= 4:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "courses.csv",
                    row=row,
                    field="credit_hours",
                    entity_id=course_id,
                    message=f"invalid credit_hours {raw.get('credit_hours')!r}",
                    suggested_fix="Use an integer between 1 and 4.",
                )
            )
            continue

        raw_type = _text(raw.get("type"))
        course_type = _normalise_course_type(raw_type)
        if course_type is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "courses.csv",
                    row=row,
                    field="type",
                    entity_id=course_id,
                    message=f"invalid course type {raw_type!r}",
                    suggested_fix="Use 'lecture' or 'lab'.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="courses.csv",
            row=row,
            field="type",
            original=raw_type,
            normalised=course_type,
            entity_id=course_id,
        )

        weekly_raw = _text(raw.get("weekly_contact_slots"))
        try:
            weekly_contact_slots = _parse_int(weekly_raw)
        except ValueError:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "courses.csv",
                    row=row,
                    field="weekly_contact_slots",
                    entity_id=course_id,
                    message=f"invalid weekly_contact_slots {weekly_raw!r}",
                    suggested_fix="Use a positive integer or leave the cell blank.",
                )
            )
            continue

        try:
            is_elective = _parse_bool(_text(raw.get("is_elective")))
        except ValueError as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "courses.csv",
                    row=row,
                    field="is_elective",
                    entity_id=course_id,
                    message=str(exc),
                    suggested_fix="Use true/false, yes/no or 1/0.",
                )
            )
            is_elective = False

        session_pattern = _text(raw.get("session_pattern")) or None
        elective_group = _text(raw.get("elective_group")) or None
        title = _text(raw.get("title")) or course_id

        try:
            course = Course(
                course_id=course_id,
                title=title,
                credit_hours=credit_hours,
                type=course_type,
                weekly_contact_slots=weekly_contact_slots,
                session_pattern=session_pattern,
                is_elective=is_elective,
                elective_group=elective_group,
            )
        except (ValidationError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "courses.csv",
                    row=row,
                    field="course_id",
                    entity_id=course_id,
                    message=f"invalid course row: {exc}",
                    suggested_fix="Check the course's numeric and pattern fields.",
                )
            )
            continue

        courses[course_id] = course
        rows[course_id] = row
    return courses, rows


def _build_sections(
    frame: pd.DataFrame, issues: list[ValidationIssue]
) -> tuple[dict[str, Section], dict[str, int]]:
    sections: dict[str, Section] = {}
    rows: dict[str, int] = {}
    for index, raw in frame.iterrows():
        row = int(index) + 2
        section_id = _text(raw.get("section_id"))
        if not section_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "sections.csv",
                    row=row,
                    field="section_id",
                    message="section_id is empty",
                    suggested_fix="Provide a unique section id.",
                )
            )
            continue
        if section_id in sections:
            issues.append(
                _issue(
                    "ERROR",
                    "E_DUPLICATE_ID",
                    "sections.csv",
                    row=row,
                    field="section_id",
                    entity_id=section_id,
                    message=f"duplicate section_id {section_id!r}",
                    suggested_fix="Make every section_id unique.",
                )
            )
            continue

        try:
            semester = _parse_int(_text(raw.get("semester")))
            size = _parse_int(_text(raw.get("size")))
        except ValueError:
            semester = None
            size = None
        if semester is None or not 1 <= semester <= 8:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "sections.csv",
                    row=row,
                    field="semester",
                    entity_id=section_id,
                    message=f"invalid semester {raw.get('semester')!r}",
                    suggested_fix="Use an integer between 1 and 8.",
                )
            )
            continue
        if size is None or size <= 0:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "sections.csv",
                    row=row,
                    field="size",
                    entity_id=section_id,
                    message=f"invalid section size {raw.get('size')!r}",
                    suggested_fix="Use a positive integer (typically 25 or 50).",
                )
            )
            continue

        program = _text(raw.get("program")) or "BSCS"
        home_building = _text(raw.get("home_building")) or "Main"
        try:
            section = Section(
                section_id=section_id,
                program=program,
                semester=semester,
                size=size,
                home_building=home_building,
            )
        except (ValidationError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "sections.csv",
                    row=row,
                    field="section_id",
                    entity_id=section_id,
                    message=f"invalid section row: {exc}",
                    suggested_fix="Check the section's numeric fields.",
                )
            )
            continue
        sections[section_id] = section
        rows[section_id] = row
    return sections, rows


def _build_teachers(
    frame: pd.DataFrame, issues: list[ValidationIssue]
) -> tuple[dict[str, Teacher], dict[str, int]]:
    teachers: dict[str, Teacher] = {}
    rows: dict[str, int] = {}
    for index, raw in frame.iterrows():
        row = int(index) + 2
        teacher_id = _text(raw.get("teacher_id"))
        if not teacher_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teachers.csv",
                    row=row,
                    field="teacher_id",
                    message="teacher_id is empty",
                    suggested_fix="Provide a unique teacher id.",
                )
            )
            continue
        if teacher_id in teachers:
            issues.append(
                _issue(
                    "ERROR",
                    "E_DUPLICATE_ID",
                    "teachers.csv",
                    row=row,
                    field="teacher_id",
                    entity_id=teacher_id,
                    message=f"duplicate teacher_id {teacher_id!r}",
                    suggested_fix="Make every teacher_id unique.",
                )
            )
            continue

        name = _text(raw.get("name")) or teacher_id
        raw_rank = _text(raw.get("rank"))
        rank = _normalise_rank(raw_rank) if raw_rank else "junior"
        if rank is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teachers.csv",
                    row=row,
                    field="rank",
                    entity_id=teacher_id,
                    message=f"invalid rank {raw_rank!r}",
                    suggested_fix="Use 'junior' or 'senior'.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="teachers.csv",
            row=row,
            field="rank",
            original=raw_rank,
            normalised=rank,
            entity_id=teacher_id,
        )

        raw_employment = _text(raw.get("employment"))
        employment = _normalise_employment(raw_employment) if raw_employment else "full_time"
        if employment is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teachers.csv",
                    row=row,
                    field="employment",
                    entity_id=teacher_id,
                    message=f"invalid employment {raw_employment!r}",
                    suggested_fix="Use 'full_time' or 'part_time'.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="teachers.csv",
            row=row,
            field="employment",
            original=raw_employment,
            normalised=employment,
            entity_id=teacher_id,
        )

        try:
            max_daily = _parse_int(_text(raw.get("max_daily_slots")), default=4)
            max_weekly = _parse_int(_text(raw.get("max_weekly_slots")), default=12)
        except ValueError:
            max_daily = None
            max_weekly = None
        if max_daily is None or max_daily <= 0:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teachers.csv",
                    row=row,
                    field="max_daily_slots",
                    entity_id=teacher_id,
                    message=f"invalid max_daily_slots {raw.get('max_daily_slots')!r}",
                    suggested_fix="Use a positive integer.",
                )
            )
            continue
        if max_weekly is None or max_weekly <= 0:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teachers.csv",
                    row=row,
                    field="max_weekly_slots",
                    entity_id=teacher_id,
                    message=f"invalid max_weekly_slots {raw.get('max_weekly_slots')!r}",
                    suggested_fix="Use a positive integer.",
                )
            )
            continue

        try:
            teacher = Teacher(
                teacher_id=teacher_id,
                name=name,
                rank=rank,  # type: ignore[arg-type]
                employment=employment,  # type: ignore[arg-type]
                max_daily_slots=max_daily,
                max_weekly_slots=max_weekly,
            )
        except (ValidationError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teachers.csv",
                    row=row,
                    field="teacher_id",
                    entity_id=teacher_id,
                    message=f"invalid teacher row: {exc}",
                    suggested_fix="Check the teacher's numeric fields.",
                )
            )
            continue
        teachers[teacher_id] = teacher
        rows[teacher_id] = row
    return teachers, rows


def _build_rooms(
    frame: pd.DataFrame,
    config: TimetableConfig,
    issues: list[ValidationIssue],
) -> tuple[dict[str, Room], dict[str, int]]:
    rooms: dict[str, Room] = {}
    rows: dict[str, int] = {}
    for index, raw in frame.iterrows():
        row = int(index) + 2
        room_id = _text(raw.get("room_id"))
        if not room_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "rooms.csv",
                    row=row,
                    field="room_id",
                    message="room_id is empty",
                    suggested_fix="Provide a unique room id.",
                )
            )
            continue
        if room_id in rooms:
            issues.append(
                _issue(
                    "ERROR",
                    "E_DUPLICATE_ID",
                    "rooms.csv",
                    row=row,
                    field="room_id",
                    entity_id=room_id,
                    message=f"duplicate room_id {room_id!r}",
                    suggested_fix="Make every room_id unique.",
                )
            )
            continue

        raw_type = _text(raw.get("type"))
        room_type = _normalise_room_type(raw_type)
        if room_type is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "rooms.csv",
                    row=row,
                    field="type",
                    entity_id=room_id,
                    message=f"invalid room type {raw_type!r}",
                    suggested_fix="Use 'lecture' or 'lab'.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="rooms.csv",
            row=row,
            field="type",
            original=raw_type,
            normalised=room_type,
            entity_id=room_id,
        )

        try:
            capacity = _parse_int(_text(raw.get("capacity")))
        except ValueError:
            capacity = None
        if capacity is None or capacity <= 0:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "rooms.csv",
                    row=row,
                    field="capacity",
                    entity_id=room_id,
                    message=f"invalid capacity {raw.get('capacity')!r}",
                    suggested_fix="Use a positive integer.",
                )
            )
            continue

        try:
            closed_slots = _parse_int_list(_text(raw.get("closed_slots")))
        except ValueError:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "rooms.csv",
                    row=row,
                    field="closed_slots",
                    entity_id=room_id,
                    message=f"invalid closed_slots {raw.get('closed_slots')!r}",
                    suggested_fix="Use semicolon-separated flat slot indices.",
                )
            )
            continue
        invalid_closed = [
            slot for slot in closed_slots if not 0 <= slot < config.total_slots
        ]
        if invalid_closed:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "rooms.csv",
                    row=row,
                    field="closed_slots",
                    entity_id=room_id,
                    message=f"closed slot(s) out of range: {invalid_closed}",
                    suggested_fix=f"Use indices between 0 and {config.total_slots - 1}.",
                )
            )
            continue

        building = _text(raw.get("building")) or "Main"
        try:
            room = Room(
                room_id=room_id,
                type=room_type,  # type: ignore[arg-type]
                capacity=capacity,
                building=building,
                closed_slots=closed_slots,
            )
        except (ValidationError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "rooms.csv",
                    row=row,
                    field="room_id",
                    entity_id=room_id,
                    message=f"invalid room row: {exc}",
                    suggested_fix="Check the room's capacity and closed slots.",
                )
            )
            continue
        rooms[room_id] = room
        rows[room_id] = row
    return rooms, rows


def _build_availability(
    frame: pd.DataFrame,
    config: TimetableConfig,
    teachers: dict[str, Teacher],
    issues: list[ValidationIssue],
) -> dict[tuple[str, int], str]:
    availability: dict[tuple[str, int], str] = {}
    row_counts: dict[str, int] = {teacher_id: 0 for teacher_id in teachers}
    day_lookup = {day.lower(): day for day in config.days}

    for index, raw in frame.iterrows():
        row = int(index) + 2
        teacher_id = _text(raw.get("teacher_id"))
        if not teacher_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teacher_availability.csv",
                    row=row,
                    field="teacher_id",
                    message="teacher_id is empty",
                    suggested_fix="Provide the teacher id this row belongs to.",
                )
            )
            continue
        row_counts[teacher_id] = row_counts.get(teacher_id, 0) + 1
        if teacher_id not in teachers:
            issues.append(
                _issue(
                    "ERROR",
                    "E_ORPHAN_FK",
                    "teacher_availability.csv",
                    row=row,
                    field="teacher_id",
                    entity_id=teacher_id,
                    message=f"availability references unknown teacher {teacher_id!r}",
                    suggested_fix="Add the teacher to teachers.csv or fix the id.",
                )
            )
            continue

        raw_day = _text(raw.get("day"))
        day = day_lookup.get(raw_day.lower())
        if day is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teacher_availability.csv",
                    row=row,
                    field="day",
                    entity_id=teacher_id,
                    message=f"unknown day {raw_day!r}",
                    suggested_fix=f"Use one of {config.days}.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="teacher_availability.csv",
            row=row,
            field="day",
            original=raw_day,
            normalised=day,
            entity_id=teacher_id,
        )

        try:
            slot = _parse_int(_text(raw.get("slot")))
        except ValueError:
            slot = None
        if slot is None or not 0 <= slot < config.slots_per_day:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teacher_availability.csv",
                    row=row,
                    field="slot",
                    entity_id=teacher_id,
                    message=f"invalid period {raw.get('slot')!r}",
                    suggested_fix=f"Use a period between 0 and {config.slots_per_day - 1}.",
                )
            )
            continue

        raw_status = _text(raw.get("status"))
        status = _normalise_availability(raw_status)
        if status is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "teacher_availability.csv",
                    row=row,
                    field="status",
                    entity_id=teacher_id,
                    message=f"invalid availability status {raw_status!r}",
                    suggested_fix="Use blocked, available, preferred or avoid.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="teacher_availability.csv",
            row=row,
            field="status",
            original=raw_status,
            normalised=status,
            entity_id=teacher_id,
        )

        availability[(teacher_id, config.flat_slot(day, slot))] = status

    for teacher_id, count in row_counts.items():
        if count == 0:
            issues.append(
                _issue(
                    "INFO",
                    "I_NO_PREFERENCES",
                    "teacher_availability.csv",
                    entity_id=teacher_id,
                    message=f"teacher {teacher_id!r} has no availability rows; defaulting to available",
                    suggested_fix="No action needed unless the teacher has restrictions.",
                )
            )
    return availability


def _build_offerings(
    frame: pd.DataFrame,
    courses: dict[str, Course],
    sections: dict[str, Section],
    teachers: dict[str, Teacher],
    issues: list[ValidationIssue],
) -> tuple[list[Offering], dict[str, int]]:
    offerings: list[Offering] = []
    rows: dict[str, int] = {}
    seen: set[str] = set()

    for index, raw in frame.iterrows():
        row = int(index) + 2
        offering_id = _text(raw.get("offering_id"))
        if not offering_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "offerings.csv",
                    row=row,
                    field="offering_id",
                    message="offering_id is empty",
                    suggested_fix="Provide a unique offering id.",
                )
            )
            continue
        if offering_id in seen:
            issues.append(
                _issue(
                    "ERROR",
                    "E_DUPLICATE_ID",
                    "offerings.csv",
                    row=row,
                    field="offering_id",
                    entity_id=offering_id,
                    message=f"duplicate offering_id {offering_id!r}",
                    suggested_fix="Make every offering_id unique.",
                )
            )
            continue
        seen.add(offering_id)

        course_id = _text(raw.get("course_id"))
        teacher_id = _text(raw.get("teacher_id"))
        section_ids = _parse_list(_text(raw.get("section_ids")))

        valid = True
        if course_id not in courses:
            issues.append(
                _issue(
                    "ERROR",
                    "E_ORPHAN_FK",
                    "offerings.csv",
                    row=row,
                    field="course_id",
                    entity_id=offering_id,
                    message=f"offering references unknown course {course_id!r}",
                    suggested_fix="Add the course to courses.csv or fix the id.",
                )
            )
            valid = False
        if teacher_id not in teachers:
            issues.append(
                _issue(
                    "ERROR",
                    "E_ORPHAN_FK",
                    "offerings.csv",
                    row=row,
                    field="teacher_id",
                    entity_id=offering_id,
                    message=f"offering references unknown teacher {teacher_id!r}",
                    suggested_fix="Add the teacher to teachers.csv or fix the id.",
                )
            )
            valid = False
        if not section_ids:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "offerings.csv",
                    row=row,
                    field="section_ids",
                    entity_id=offering_id,
                    message="offering has no section ids",
                    suggested_fix="List at least one section id, separated by semicolons.",
                )
            )
            valid = False
        for section_id in section_ids:
            if section_id not in sections:
                issues.append(
                    _issue(
                        "ERROR",
                        "E_ORPHAN_FK",
                        "offerings.csv",
                        row=row,
                        field="section_ids",
                        entity_id=offering_id,
                        message=f"offering references unknown section {section_id!r}",
                        suggested_fix="Add the section to sections.csv or fix the id.",
                    )
                )
                valid = False

        if not valid:
            continue

        try:
            offering = Offering(
                offering_id=offering_id,
                course_id=course_id,
                section_ids=section_ids,
                teacher_id=teacher_id,
            )
        except (ValidationError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "offerings.csv",
                    row=row,
                    field="offering_id",
                    entity_id=offering_id,
                    message=f"invalid offering row: {exc}",
                    suggested_fix="Check the offering's ids.",
                )
            )
            continue
        offerings.append(offering)
        rows[offering_id] = row
    return offerings, rows


def _build_student_demands(
    frame: pd.DataFrame,
    config: TimetableConfig,
    sections: dict[str, Section],
    issues: list[ValidationIssue],
) -> list[StudentDemand]:
    demands: list[StudentDemand] = []
    seen: set[str] = set()
    day_lookup = {day.lower(): day for day in config.days}

    for index, raw in frame.iterrows():
        row = int(index) + 2
        demand_id = _text(raw.get("demand_id"))
        if not demand_id:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "student_demands.csv",
                    row=row,
                    field="demand_id",
                    message="demand_id is empty",
                    suggested_fix="Provide a unique demand id.",
                )
            )
            continue
        if demand_id in seen:
            issues.append(
                _issue(
                    "ERROR",
                    "E_DUPLICATE_ID",
                    "student_demands.csv",
                    row=row,
                    field="demand_id",
                    entity_id=demand_id,
                    message=f"duplicate demand_id {demand_id!r}",
                    suggested_fix="Make every demand_id unique.",
                )
            )
            continue
        seen.add(demand_id)

        section_id = _text(raw.get("section_id"))
        if section_id not in sections:
            issues.append(
                _issue(
                    "ERROR",
                    "E_ORPHAN_FK",
                    "student_demands.csv",
                    row=row,
                    field="section_id",
                    entity_id=demand_id,
                    message=f"student demand references unknown section {section_id!r}",
                    suggested_fix="Add the section to sections.csv or fix the id.",
                )
            )
            continue

        raw_rule = _text(raw.get("rule_type"))
        rule_type = _normalise_demand_rule(raw_rule)
        if rule_type is None:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "student_demands.csv",
                    row=row,
                    field="rule_type",
                    entity_id=demand_id,
                    message=f"invalid demand rule {raw_rule!r}",
                    suggested_fix="Use no_first_slot, no_last_slot or free_day.",
                )
            )
            continue
        _normalisation_info(
            issues,
            file="student_demands.csv",
            row=row,
            field="rule_type",
            original=raw_rule,
            normalised=rule_type,
            entity_id=demand_id,
        )

        raw_day = _text(raw.get("target_day"))
        target_day: str | None = None
        if raw_day:
            target_day = day_lookup.get(raw_day.lower())
            if target_day is None:
                issues.append(
                    _issue(
                        "ERROR",
                        "E_INVALID_VALUE",
                        "student_demands.csv",
                        row=row,
                        field="target_day",
                        entity_id=demand_id,
                        message=f"unknown target_day {raw_day!r}",
                        suggested_fix=f"Use one of {config.days} or leave the cell blank.",
                    )
                )
                continue
            _normalisation_info(
                issues,
                file="student_demands.csv",
                row=row,
                field="target_day",
                original=raw_day,
                normalised=target_day,
                entity_id=demand_id,
            )

        try:
            weight = _parse_float(_text(raw.get("weight")), default=1.0)
        except ValueError:
            weight = None
        if weight is None or weight < 0:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "student_demands.csv",
                    row=row,
                    field="weight",
                    entity_id=demand_id,
                    message=f"invalid weight {raw.get('weight')!r}",
                    suggested_fix="Use a non-negative number.",
                )
            )
            continue

        try:
            demand = StudentDemand(
                demand_id=demand_id,
                section_id=section_id,
                rule_type=rule_type,  # type: ignore[arg-type]
                target_day=target_day,
                weight=weight,
            )
        except (ValidationError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_VALUE",
                    "student_demands.csv",
                    row=row,
                    field="demand_id",
                    entity_id=demand_id,
                    message=f"invalid student demand row: {exc}",
                    suggested_fix="Check the rule type, target day and weight.",
                )
            )
            continue
        demands.append(demand)
    return demands


# ---------------------------------------------------------------------------
# Feasibility pre-checks (Pass 3)
# ---------------------------------------------------------------------------


def _has_three_consecutive_slots(
    config: TimetableConfig, blocked: set[int]
) -> bool:
    for day_index in range(len(config.days)):
        for period in range(config.slots_per_day - 2):
            start = day_index * config.slots_per_day + period
            if all(start + offset not in blocked for offset in range(3)):
                return True
    return False


def _run_feasibility_checks(
    *,
    config: TimetableConfig,
    courses: dict[str, Course],
    sections: dict[str, Section],
    teachers: dict[str, Teacher],
    rooms: dict[str, Room],
    offerings: list[Offering],
    offering_rows: dict[str, int],
    course_rows: dict[str, int],
    availability: dict[tuple[str, int], str],
    issues: list[ValidationIssue],
) -> dict[str, Any]:
    total_slots = config.total_slots

    teacher_demand = {teacher_id: 0 for teacher_id in teachers}
    section_demand = {section_id: 0 for section_id in sections}
    for offering in offerings:
        course = courses[offering.course_id]
        slots = course.weekly_contact_slots
        teacher_demand[offering.teacher_id] += slots
        for section_id in offering.section_ids:
            section_demand[section_id] += slots

    teacher_available: dict[str, int] = {}
    for teacher_id, teacher in teachers.items():
        available = sum(
            1
            for slot in range(total_slots)
            if availability.get((teacher_id, slot), "available") != "blocked"
        )
        teacher_available[teacher_id] = available
        demand = teacher_demand[teacher_id]
        if demand > available:
            issues.append(
                _issue(
                    "ERROR",
                    "E_TEACHER_OVERLOAD",
                    "teacher_availability.csv",
                    entity_id=teacher_id,
                    message=(
                        f"teacher {teacher_id!r} is assigned {demand} weekly slots "
                        f"but only {available} are available"
                    ),
                    suggested_fix="Reduce the teacher's load or free more availability slots.",
                )
            )
        if demand > teacher.max_weekly_slots:
            issues.append(
                _issue(
                    "WARN",
                    "W_EXCEEDS_MAX_WEEKLY",
                    "teachers.csv",
                    entity_id=teacher_id,
                    message=(
                        f"teacher {teacher_id!r} is assigned {demand} slots, above "
                        f"max_weekly_slots={teacher.max_weekly_slots}"
                    ),
                    suggested_fix="Lower the load or raise the teacher's weekly limit.",
                )
            )
        if available < 2 * demand:
            issues.append(
                _issue(
                    "WARN",
                    "W_TIGHT_AVAILABILITY",
                    "teacher_availability.csv",
                    entity_id=teacher_id,
                    message=(
                        f"teacher {teacher_id!r} has only {available} available slots "
                        f"for {demand} demanded slots"
                    ),
                    suggested_fix="Free more slots or reduce the teacher's load.",
                )
            )

    for section_id, demand in section_demand.items():
        if demand > total_slots:
            issues.append(
                _issue(
                    "ERROR",
                    "E_SECTION_OVERLOAD",
                    "offerings.csv",
                    entity_id=section_id,
                    message=(
                        f"section {section_id!r} is assigned {demand} weekly slots "
                        f"but only {total_slots} exist"
                    ),
                    suggested_fix="Remove some offerings from the section.",
                )
            )

    for offering in offerings:
        course = courses[offering.course_id]
        audience = sum(
            sections[section_id].size
            for section_id in offering.section_ids
            if section_id in sections
        )
        suitable = [
            room
            for room in rooms.values()
            if room.type == course.type and room.capacity >= audience
        ]
        if not suitable:
            issues.append(
                _issue(
                    "ERROR",
                    "E_NO_SUITABLE_ROOM",
                    "offerings.csv",
                    row=offering_rows.get(offering.offering_id),
                    entity_id=offering.offering_id,
                    message=(
                        f"offering {offering.offering_id!r} needs a {course.type} room "
                        f"with capacity >= {audience}, but none exists"
                    ),
                    suggested_fix="Add a suitable room or reduce the combined section size.",
                )
            )
        elif len(suitable) < 2:
            issues.append(
                _issue(
                    "WARN",
                    "W_SCARCE_ROOMS",
                    "offerings.csv",
                    row=offering_rows.get(offering.offering_id),
                    entity_id=offering.offering_id,
                    message=(
                        f"offering {offering.offering_id!r} has only one suitable room"
                    ),
                    suggested_fix="Add another suitable room if possible.",
                )
            )

    blocked_for_labs: set[int] = set(config.reserved_blocks)
    if config.friday_break_is_hard:
        blocked_for_labs.update(config.friday_break_slots)
    for course_id, course in courses.items():
        if course.type != "lab":
            continue
        if not any(length >= 3 for length in course.session_lengths):
            continue
        if not _has_three_consecutive_slots(config, blocked_for_labs):
            issues.append(
                _issue(
                    "ERROR",
                    "E_NO_LAB_BLOCK",
                    "courses.csv",
                    row=course_rows.get(course_id),
                    entity_id=course_id,
                    message=(
                        f"lab course {course_id!r} needs a 3-slot block but no day "
                        "has three consecutive non-blocked slots"
                    ),
                    suggested_fix="Free a 3-slot window or change the lab's session pattern.",
                )
            )

    lecture_demand = sum(
        courses[offering.course_id].weekly_contact_slots
        for offering in offerings
        if courses[offering.course_id].type == "lecture"
    )
    lab_demand = sum(
        courses[offering.course_id].weekly_contact_slots
        for offering in offerings
        if courses[offering.course_id].type == "lab"
    )
    lecture_rooms = sum(1 for room in rooms.values() if room.type == "lecture")
    lab_rooms = sum(1 for room in rooms.values() if room.type == "lab")
    lecture_supply = lecture_rooms * total_slots
    lab_supply = lab_rooms * total_slots

    for label, demand, supply in (
        ("lecture", lecture_demand, lecture_supply),
        ("lab", lab_demand, lab_supply),
    ):
        if demand > supply:
            issues.append(
                _issue(
                    "ERROR",
                    "E_GLOBAL_CAPACITY",
                    "rooms.csv",
                    entity_id=label,
                    message=(
                        f"total {label} demand ({demand} slots) exceeds "
                        f"{label} room supply ({supply} slots)"
                    ),
                    suggested_fix=f"Add more {label} rooms or reduce {label} offerings.",
                )
            )
        elif supply > 0 and demand > 0.85 * supply:
            issues.append(
                _issue(
                    "WARN",
                    "W_HIGH_UTILIZATION",
                    "rooms.csv",
                    entity_id=label,
                    message=(
                        f"{label} room utilisation is {demand / supply:.1%}, "
                        "above the 85% warning threshold"
                    ),
                    suggested_fix="Add capacity or spread demand across room types.",
                )
            )

    total_supply = lecture_supply + lab_supply
    stats: dict[str, Any] = {
        "total_weekly_slots": total_slots,
        "course_count": len(courses),
        "section_count": len(sections),
        "teacher_count": len(teachers),
        "room_count": len(rooms),
        "offering_count": len(offerings),
        "teacher_demand_slots": sum(teacher_demand.values()),
        "teacher_available_slots": sum(teacher_available.values()),
        "lecture_demand_slots": lecture_demand,
        "lab_demand_slots": lab_demand,
        "lecture_supply_slots": lecture_supply,
        "lab_supply_slots": lab_supply,
        "lecture_utilization": (lecture_demand / lecture_supply) if lecture_supply else 0.0,
        "lab_utilization": (lab_demand / lab_supply) if lab_supply else 0.0,
        "overall_utilization": (
            (lecture_demand + lab_demand) / total_supply if total_supply else 0.0
        ),
        "teacher_demand_by_id": dict(teacher_demand),
        "section_demand_by_id": dict(section_demand),
        "teacher_available_by_id": dict(teacher_available),
    }
    return stats


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_dataset(source: str | Path) -> tuple[Dataset | None, ValidationReport]:
    """Load and validate a dataset directory or ZIP archive.

    Returns ``(dataset, report)``. ``dataset`` is ``None`` whenever the report
    contains at least one ``ERROR``; warnings and infos do not block loading.
    """

    source_path = Path(source)
    issues: list[ValidationIssue] = []

    if not source_path.exists():
        issues.append(
            _issue(
                "ERROR",
                "E_SOURCE_NOT_FOUND",
                str(source_path),
                message=f"dataset source {source_path} does not exist",
                suggested_fix="Pass an existing dataset directory or .zip archive.",
            )
        )
        return None, ValidationReport.from_issues(issues)

    try:
        payload = _read_source(source_path)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        issues.append(
            _issue(
                "ERROR",
                "E_INVALID_SOURCE",
                str(source_path),
                message=f"cannot read dataset source: {exc}",
                suggested_fix="Pass a directory containing CSVs or a valid .zip archive.",
            )
        )
        return None, ValidationReport.from_issues(issues)

    config, config_issues = _load_config(payload.get("config.json"))
    issues.extend(config_issues)

    frames: dict[str, pd.DataFrame] = {}
    for name in ALL_DATA_FILES:
        data = payload.get(name)
        if data is None:
            if name in REQUIRED_FILES:
                issues.append(
                    _issue(
                        "ERROR",
                        "E_MISSING_FILE",
                        name,
                        message=f"required file {name} is missing",
                        suggested_fix=f"Add {name} to the dataset.",
                    )
                )
            continue
        try:
            frame = _read_csv(data)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            issues.append(
                _issue(
                    "ERROR",
                    "E_INVALID_CSV",
                    name,
                    message=f"cannot parse {name}: {exc}",
                    suggested_fix="Check the CSV formatting and encoding.",
                )
            )
            continue
        frames[name] = frame

    def usable(name: str) -> bool:
        frame = frames.get(name)
        return frame is not None and _check_columns(frame, name, issues)

    courses: dict[str, Course] = {}
    course_rows: dict[str, int] = {}
    sections: dict[str, Section] = {}
    teachers: dict[str, Teacher] = {}
    rooms: dict[str, Room] = {}
    offerings: list[Offering] = []
    offering_rows: dict[str, int] = {}
    availability: dict[tuple[str, int], str] = {}
    student_demands: list[StudentDemand] = []

    if usable("courses.csv"):
        courses, course_rows = _build_courses(frames["courses.csv"], issues)
    if usable("sections.csv"):
        sections, _ = _build_sections(frames["sections.csv"], issues)
    if usable("teachers.csv"):
        teachers, _ = _build_teachers(frames["teachers.csv"], issues)
    if usable("rooms.csv"):
        rooms, _ = _build_rooms(frames["rooms.csv"], config, issues)
    if usable("offerings.csv"):
        offerings, offering_rows = _build_offerings(
            frames["offerings.csv"], courses, sections, teachers, issues
        )
    if usable("teacher_availability.csv"):
        availability = _build_availability(
            frames["teacher_availability.csv"], config, teachers, issues
        )
    else:
        for teacher_id in teachers:
            issues.append(
                _issue(
                    "INFO",
                    "I_NO_PREFERENCES",
                    "teacher_availability.csv",
                    entity_id=teacher_id,
                    message=(
                        f"teacher {teacher_id!r} has no availability rows; "
                        "defaulting to available"
                    ),
                    suggested_fix="No action needed unless the teacher has restrictions.",
                )
            )
    if usable("student_demands.csv"):
        student_demands = _build_student_demands(
            frames["student_demands.csv"], config, sections, issues
        )

    stats = _run_feasibility_checks(
        config=config,
        courses=courses,
        sections=sections,
        teachers=teachers,
        rooms=rooms,
        offerings=offerings,
        offering_rows=offering_rows,
        course_rows=course_rows,
        availability=availability,
        issues=issues,
    )

    report = ValidationReport.from_issues(issues, stats)
    if not report.is_valid:
        return None, report

    try:
        dataset = Dataset(
            config=config,
            courses=courses,
            sections=sections,
            teachers=teachers,
            availability=availability,  # type: ignore[arg-type]
            rooms=rooms,
            offerings=offerings,
            student_demands=student_demands,
        )
    except (ValidationError, ValueError) as exc:
        issues.append(
            _issue(
                "ERROR",
                "E_DATASET_INVALID",
                "dataset",
                message=f"validated tables could not form a Dataset: {exc}",
                suggested_fix="Fix the cross-table references reported above.",
            )
        )
        return None, ValidationReport.from_issues(issues, stats)

    return dataset, report


def validate_dataset(dataset: Dataset) -> ValidationReport:
    """Run Spec 1's feasibility pre-checks on an in-memory dataset.

    Repair rebuilds a ``Dataset`` after a disruption and must know immediately
    whether any timetable can still exist.  Reusing the exact Pass 3 helper
    keeps that answer identical to the loader's and avoids a second, drifting
    feasibility implementation.
    """

    issues: list[ValidationIssue] = []
    stats = _run_feasibility_checks(
        config=dataset.config,
        courses=dataset.courses,
        sections=dataset.sections,
        teachers=dataset.teachers,
        rooms=dataset.rooms,
        offerings=dataset.offerings,
        offering_rows={},
        course_rows={},
        availability=dataset.availability,
        issues=issues,
    )
    return ValidationReport.from_issues(issues, stats)
