"""Deterministic CSV/JSON export for validated :class:`Dataset` objects."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .schemas import Dataset

COURSE_FIELDS = (
    "course_id",
    "title",
    "credit_hours",
    "type",
    "weekly_contact_slots",
    "session_pattern",
    "is_elective",
    "elective_group",
)
SECTION_FIELDS = ("section_id", "program", "semester", "size", "home_building")
TEACHER_FIELDS = (
    "teacher_id",
    "name",
    "rank",
    "employment",
    "max_daily_slots",
    "max_weekly_slots",
)
ROOM_FIELDS = ("room_id", "type", "capacity", "building", "closed_slots")
OFFERING_FIELDS = ("offering_id", "course_id", "section_ids", "teacher_id")
AVAILABILITY_FIELDS = ("teacher_id", "day", "slot", "status")
DEMAND_FIELDS = ("demand_id", "section_id", "rule_type", "target_day", "weight")


def _write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _format_optional(value: Any) -> str:
    return "" if value is None else str(value)


def export_dataset(
    dataset: Dataset,
    out_dir: str | Path,
    *,
    description: str | None = None,
) -> Path:
    """Write ``dataset`` to ``out_dir`` as CSVs, ``config.json`` and a description.

    Rows are sorted by their primary key (and availability by teacher/slot) so
    two exports of the same dataset are byte-for-byte identical.
    """

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    config_payload = dataset.config.model_dump(mode="json")
    (target / "config.json").write_text(
        json.dumps(config_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    _write_csv(
        target / "courses.csv",
        COURSE_FIELDS,
        (
            {
                "course_id": course.course_id,
                "title": course.title,
                "credit_hours": course.credit_hours,
                "type": course.type,
                "weekly_contact_slots": course.weekly_contact_slots,
                "session_pattern": course.session_pattern,
                "is_elective": _bool_text(course.is_elective),
                "elective_group": _format_optional(course.elective_group),
            }
            for course in (dataset.courses[key] for key in sorted(dataset.courses))
        ),
    )

    _write_csv(
        target / "sections.csv",
        SECTION_FIELDS,
        (
            {
                "section_id": section.section_id,
                "program": section.program,
                "semester": section.semester,
                "size": section.size,
                "home_building": section.home_building,
            }
            for section in (dataset.sections[key] for key in sorted(dataset.sections))
        ),
    )

    _write_csv(
        target / "teachers.csv",
        TEACHER_FIELDS,
        (
            {
                "teacher_id": teacher.teacher_id,
                "name": teacher.name,
                "rank": teacher.rank,
                "employment": teacher.employment,
                "max_daily_slots": teacher.max_daily_slots,
                "max_weekly_slots": teacher.max_weekly_slots,
            }
            for teacher in (dataset.teachers[key] for key in sorted(dataset.teachers))
        ),
    )

    _write_csv(
        target / "rooms.csv",
        ROOM_FIELDS,
        (
            {
                "room_id": room.room_id,
                "type": room.type,
                "capacity": room.capacity,
                "building": room.building,
                "closed_slots": ";".join(str(slot) for slot in room.closed_slots),
            }
            for room in (dataset.rooms[key] for key in sorted(dataset.rooms))
        ),
    )

    _write_csv(
        target / "offerings.csv",
        OFFERING_FIELDS,
        (
            {
                "offering_id": offering.offering_id,
                "course_id": offering.course_id,
                "section_ids": ";".join(offering.section_ids),
                "teacher_id": offering.teacher_id,
            }
            for offering in sorted(dataset.offerings, key=lambda item: item.offering_id)
        ),
    )

    def availability_rows() -> Iterable[dict[str, Any]]:
        # The in-memory table is dense; write only non-default rows so the CSV
        # stays sparse and a teacher with no preferences really has zero rows.
        for (teacher_id, flat_slot), status in sorted(
            dataset.availability.items(), key=lambda item: (item[0][0], item[0][1])
        ):
            if status == "available":
                continue
            day_index, period = dataset.config.day_period(flat_slot)
            yield {
                "teacher_id": teacher_id,
                "day": dataset.config.days[day_index],
                "slot": period,
                "status": status,
            }

    _write_csv(target / "teacher_availability.csv", AVAILABILITY_FIELDS, availability_rows())

    _write_csv(
        target / "student_demands.csv",
        DEMAND_FIELDS,
        (
            {
                "demand_id": demand.demand_id,
                "section_id": demand.section_id,
                "rule_type": demand.rule_type,
                "target_day": _format_optional(demand.target_day),
                "weight": demand.weight,
            }
            for demand in sorted(
                dataset.student_demands, key=lambda item: item.demand_id
            )
        ),
    )

    description_text = description or render_data_description(dataset)
    (target / "data_description.md").write_text(description_text, encoding="utf-8")
    return target


def dataset_summary(dataset: Dataset) -> dict[str, Any]:
    """Return the counts and utilisation numbers used in descriptions/tests."""

    total_slots = dataset.config.total_slots
    lecture_rooms = sum(1 for room in dataset.rooms.values() if room.type == "lecture")
    lab_rooms = sum(1 for room in dataset.rooms.values() if room.type == "lab")
    lecture_demand = sum(
        dataset.courses[offering.course_id].weekly_contact_slots
        for offering in dataset.offerings
        if dataset.courses[offering.course_id].type == "lecture"
    )
    lab_demand = sum(
        dataset.courses[offering.course_id].weekly_contact_slots
        for offering in dataset.offerings
        if dataset.courses[offering.course_id].type == "lab"
    )
    lecture_supply = lecture_rooms * total_slots
    lab_supply = lab_rooms * total_slots
    total_supply = lecture_supply + lab_supply
    return {
        "courses": len(dataset.courses),
        "sections": len(dataset.sections),
        "teachers": len(dataset.teachers),
        "rooms": len(dataset.rooms),
        "lecture_rooms": lecture_rooms,
        "lab_rooms": lab_rooms,
        "offerings": len(dataset.offerings),
        "student_demands": len(dataset.student_demands),
        "total_weekly_slots": total_slots,
        "lecture_demand_slots": lecture_demand,
        "lab_demand_slots": lab_demand,
        "lecture_supply_slots": lecture_supply,
        "lab_supply_slots": lab_supply,
        "lecture_utilization": (lecture_demand / lecture_supply) if lecture_supply else 0.0,
        "lab_utilization": (lab_demand / lab_supply) if lab_supply else 0.0,
        "overall_utilization": (
            (lecture_demand + lab_demand) / total_supply if total_supply else 0.0
        ),
    }


def render_data_description(dataset: Dataset, *, title: str | None = None) -> str:
    """Render a human-readable Markdown description of a dataset."""

    summary = dataset_summary(dataset)
    heading = title or "Dataset Description"
    lines = [
        f"# {heading}",
        "",
        "This dataset is synthetic and anonymized. Teacher names are display labels "
        "only; no real personal data is included.",
        "",
        "## Counts",
        "",
        "| Entity | Count |",
        "| :--- | ---: |",
        f"| Courses | {summary['courses']} |",
        f"| Sections | {summary['sections']} |",
        f"| Teachers | {summary['teachers']} |",
        f"| Rooms | {summary['rooms']} |",
        f"| Lecture rooms | {summary['lecture_rooms']} |",
        f"| Labs | {summary['lab_rooms']} |",
        f"| Offerings | {summary['offerings']} |",
        f"| Student demands | {summary['student_demands']} |",
        "",
        "## Weekly geometry",
        "",
        f"- Teaching days: {', '.join(dataset.config.days)}",
        f"- Periods per day: {dataset.config.slots_per_day}",
        f"- Total weekly slots: {summary['total_weekly_slots']}",
        f"- Friday break slots (flat): {dataset.config.friday_break_slots}",
        f"- Friday break is hard: {dataset.config.friday_break_is_hard}",
        f"- Reserved blocks (flat): {dataset.config.reserved_blocks}",
        "",
        "## Utilisation",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Lecture demand (slots) | {summary['lecture_demand_slots']} |",
        f"| Lab demand (slots) | {summary['lab_demand_slots']} |",
        f"| Lecture supply (slots) | {summary['lecture_supply_slots']} |",
        f"| Lab supply (slots) | {summary['lab_supply_slots']} |",
        f"| Lecture utilisation | {summary['lecture_utilization']:.1%} |",
        f"| Lab utilisation | {summary['lab_utilization']:.1%} |",
        f"| Overall utilisation | {summary['overall_utilization']:.1%} |",
        "",
        "## Files",
        "",
        "| File | Contents |",
        "| :--- | :--- |",
        "| `config.json` | Slot structure, break windows and objective weights |",
        "| `courses.csv` | Course catalogue, credit hours and session patterns |",
        "| `sections.csv` | Student batches and sizes |",
        "| `teachers.csv` | Anonymized faculty, rank, employment and load limits |",
        "| `teacher_availability.csv` | Explicit blocked/preferred/avoid slots |",
        "| `rooms.csv` | Lecture halls and labs with capacities |",
        "| `offerings.csv` | Weekly course-section-teacher assignments |",
        "| `student_demands.csv` | Optional soft-constraint requests (S10) |",
        "",
        "## Schema",
        "",
        "| File | Fields |",
        "| :--- | :--- |",
        "| `config.json` | `days`, `slots_per_day`, `slot_labels`, `friday_break_slots`, `friday_break_is_hard`, `reserved_blocks`, `weights`, `hard_weight` |",
        "| `courses.csv` | `course_id`, `title`, `credit_hours`, `type`, `weekly_contact_slots`, `session_pattern`, `is_elective`, `elective_group` |",
        "| `sections.csv` | `section_id`, `program`, `semester`, `size`, `home_building` |",
        "| `teachers.csv` | `teacher_id`, `name`, `rank`, `employment`, `max_daily_slots`, `max_weekly_slots` |",
        "| `teacher_availability.csv` | `teacher_id`, `day`, `slot`, `status` (`blocked`, `available`, `preferred`, `avoid`) |",
        "| `rooms.csv` | `room_id`, `type`, `capacity`, `building`, `closed_slots` |",
        "| `offerings.csv` | `offering_id`, `course_id`, `section_ids`, `teacher_id` |",
        "| `student_demands.csv` | `demand_id`, `section_id`, `rule_type`, `target_day`, `weight` |",
        "",
        "Semicolon-separated list fields (`section_ids`, `closed_slots`) use `;` as the separator.",
        "",
        "## Notes",
        "",
        "- Missing availability rows mean `available` by default.",
        "- A shared elective is represented by one offering with several section ids; "
        "its audience is the sum of those section sizes.",
        "- A 3-credit lab uses the session pattern `3`, which Spec 2 expands into one "
        "event of duration 3.",
        "",
    ]
    return "\n".join(lines)


def write_data_description(
    dataset: Dataset, path: str | Path, *, title: str | None = None
) -> Path:
    """Write a Markdown description and return its path."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_data_description(dataset, title=title), encoding="utf-8")
    return target
