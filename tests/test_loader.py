"""Tests for the Spec 1 loader, generator, scaler and CLI."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from timetabler.data import (
    export_dataset,
    generate_base_dataset,
    load_dataset,
    scale_dataset,
    validate_dataset,
)
from timetabler.data.generator import main
from timetabler.data.schemas import TimetableConfig


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _write_defective_bundle(root: Path) -> None:
    """Create a small bundle containing the five defects required by Spec 1."""

    root.mkdir(parents=True, exist_ok=True)
    config = TimetableConfig()
    _write(root / "config.json", json.dumps(config.model_dump(mode="json")))

    _write(
        root / "courses.csv",
        "course_id,title,credit_hours,type,weekly_contact_slots,session_pattern,is_elective,elective_group\n"
        "CS-101,Theory A,3,lecture,3,1+1+1,false,\n"
        "CS-102,Theory B,3,lecture,3,1+1+1,false,\n"
        "CS-103,Bad Credit,-1,lecture,3,1+1+1,false,\n"
        "CS-201L,Lab A,3,lab,3,3,false,\n",
    )
    _write(
        root / "sections.csv",
        "section_id,program,semester,size,home_building\n"
        "SEC-A,BSCS,5,25,Main\n"
        "SEC-B,BSCS,5,25,Main\n",
    )
    _write(
        root / "teachers.csv",
        "teacher_id,name,rank,employment,max_daily_slots,max_weekly_slots\n"
        "T-001,Faculty 01,junior,full_time,4,12\n"
        "T-002,Faculty 02,junior,full_time,4,12\n",
    )
    _write(
        root / "rooms.csv",
        "room_id,type,capacity,building,closed_slots\n"
        "R-101,lecture,30,Main,\n"
        "LAB-01,lab,10,CS,\n"
        "R-101,lecture,30,Main,\n",
    )
    _write(
        root / "offerings.csv",
        "offering_id,course_id,section_ids,teacher_id\n"
        "OFF-001,CS-101,SEC-A,T-001\n"
        "OFF-002,CS-102,SEC-A,T-001\n"
        "OFF-003,CS-201L,SEC-A,T-002\n",
    )

    # Row 2 is an orphan teacher; the remaining 25 rows leave T-001 with only
    # five available slots, below the six slots demanded by OFF-001/OFF-002.
    availability_rows = ["teacher_id,day,slot,status", "T-999,Mon,0,blocked"]
    blocked = 0
    for day in config.days:
        for slot in range(config.slots_per_day):
            if blocked >= 25:
                break
            availability_rows.append(f"T-001,{day},{slot},blocked")
            blocked += 1
        if blocked >= 25:
            break
    _write(root / "teacher_availability.csv", "\n".join(availability_rows) + "\n")


def _write_dirty_but_valid_bundle(root: Path) -> None:
    """A tiny valid bundle whose values need normalisation."""

    root.mkdir(parents=True, exist_ok=True)
    _write(root / "config.json", json.dumps(TimetableConfig().model_dump(mode="json")))
    _write(
        root / "courses.csv",
        "course_id,title,credit_hours,type,weekly_contact_slots,session_pattern,is_elective,elective_group\n"
        "CS-101,Theory A,3, LECTURE ,,,false,\n"
        "CS-201L,Lab A,3, LAB ,,,false,\n",
    )
    _write(
        root / "sections.csv",
        "section_id,program,semester,size,home_building\n"
        "SEC-A,BSCS,5,25,\n",
    )
    _write(
        root / "teachers.csv",
        "teacher_id,name,rank,employment,max_daily_slots,max_weekly_slots\n"
        "T-001,Faculty 01,Senior,Full-Time,,\n",
    )
    _write(
        root / "teacher_availability.csv",
        "teacher_id,day,slot,status\n"
        "T-001,mon,0, AVAILABLE \n",
    )
    _write(
        root / "rooms.csv",
        "room_id,type,capacity,building,closed_slots\n"
        "R-101, LECTURE ,30,,\n"
        "LAB-01, LAB ,30,,\n",
    )
    _write(
        root / "offerings.csv",
        "offering_id,course_id,section_ids,teacher_id\n"
        "OFF-001,CS-101,SEC-A,T-001\n"
        "OFF-002,CS-201L,SEC-A,T-001\n",
    )


def test_all_five_defects_are_reported(tmp_path: Path) -> None:
    root = tmp_path / "defective"
    _write_defective_bundle(root)

    dataset, report = load_dataset(root)

    assert dataset is None
    assert report.is_valid is False
    by_code: dict[str, list] = {}
    for issue in report.issues:
        by_code.setdefault(issue.code, []).append(issue)

    duplicate = [
        issue
        for issue in by_code.get("E_DUPLICATE_ID", [])
        if issue.entity_id == "R-101"
    ]
    assert duplicate and duplicate[0].row == 4

    orphan = [
        issue
        for issue in by_code.get("E_ORPHAN_FK", [])
        if issue.entity_id == "T-999"
    ]
    assert orphan and orphan[0].row == 2

    invalid_credit = [
        issue
        for issue in by_code.get("E_INVALID_VALUE", [])
        if issue.entity_id == "CS-103"
    ]
    assert invalid_credit and invalid_credit[0].row == 4

    overload = [
        issue
        for issue in by_code.get("E_TEACHER_OVERLOAD", [])
        if issue.entity_id == "T-001"
    ]
    assert overload and overload[0].row is None

    no_room = [
        issue
        for issue in by_code.get("E_NO_SUITABLE_ROOM", [])
        if issue.entity_id == "OFF-003"
    ]
    assert no_room and no_room[0].row == 4


def test_dirty_values_are_normalised(tmp_path: Path) -> None:
    root = tmp_path / "dirty"
    _write_dirty_but_valid_bundle(root)

    dataset, report = load_dataset(root)

    assert dataset is not None, [issue.message for issue in report.issues]
    assert report.error_count == 0
    assert dataset.courses["CS-101"].type == "lecture"
    assert dataset.courses["CS-101"].session_pattern == "1+1+1"
    assert dataset.courses["CS-201L"].type == "lab"
    assert dataset.courses["CS-201L"].session_pattern == "3"
    assert dataset.teachers["T-001"].rank == "senior"
    assert dataset.teachers["T-001"].employment == "full_time"
    assert dataset.availability[("T-001", 0)] == "available"
    assert dataset.rooms["R-101"].type == "lecture"
    assert dataset.rooms["LAB-01"].type == "lab"
    assert any(issue.code == "I_NORMALIZED" for issue in report.issues)


def test_generator_and_scaler_pass_validation(tmp_path: Path) -> None:
    base = generate_base_dataset(seed=42)
    assert len(base.courses) == 105
    assert len(base.sections) == 16
    assert len(base.teachers) == 36
    assert len(base.rooms) == 13
    assert len(base.offerings) == 105
    assert len(base.student_demands) == 8

    variants = {
        "base": base,
        "scaled_50": scale_dataset(base, 0.5, seed=42),
        "scaled_100": scale_dataset(base, 1.0, seed=42),
        "scaled_150": scale_dataset(base, 1.5, seed=42),
    }
    expected_counts = {
        "base": (105, 16, 36, 13),
        "scaled_50": (53, 8, 18, 7),
        "scaled_100": (105, 16, 36, 13),
        "scaled_150": (158, 24, 54, 20),
    }

    for name, dataset in variants.items():
        out = tmp_path / name
        export_dataset(dataset, out)
        loaded, report = load_dataset(out)
        assert loaded is not None, [issue.message for issue in report.issues]
        assert report.error_count == 0, [
            issue.message for issue in report.issues if issue.level == "ERROR"
        ]
        courses, sections, teachers, rooms = expected_counts[name]
        assert len(loaded.courses) == courses
        assert len(loaded.sections) == sections
        assert len(loaded.teachers) == teachers
        assert len(loaded.rooms) == rooms

        # Exporting the same dataset twice must be byte-for-byte identical.
        out_again = tmp_path / f"{name}_again"
        export_dataset(dataset, out_again)
        for csv_path in sorted(out.glob("*.csv")):
            assert csv_path.read_bytes() == (out_again / csv_path.name).read_bytes()


def test_validate_dataset_runs_feasibility_checks_in_memory() -> None:
    dataset, report = load_dataset("data/base")
    assert dataset is not None, report
    assert validate_dataset(dataset).error_count == 0

    teacher_id = sorted(dataset.teachers)[0]
    availability = dict(dataset.availability)
    for slot in range(dataset.config.total_slots):
        availability[(teacher_id, slot)] = "blocked"
    blocked = dataset.model_copy(update={"availability": availability})
    blocked_report = validate_dataset(blocked)
    assert any(
        issue.code == "E_TEACHER_OVERLOAD" and issue.entity_id == teacher_id
        for issue in blocked_report.issues
    )


def test_same_seed_produces_identical_exports(tmp_path: Path) -> None:
    first = generate_base_dataset(seed=42)
    second = generate_base_dataset(seed=42)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    export_dataset(first, first_dir)
    export_dataset(second, second_dir)

    for path in sorted(first_dir.iterdir()):
        assert path.read_bytes() == (second_dir / path.name).read_bytes()


def test_zip_source_round_trip(tmp_path: Path) -> None:
    dataset = generate_base_dataset(seed=42)
    source = tmp_path / "source"
    export_dataset(dataset, source)
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for path in sorted(source.iterdir()):
            handle.write(path, arcname=path.name)

    loaded, report = load_dataset(archive)

    assert loaded is not None, [issue.message for issue in report.issues]
    assert report.error_count == 0
    assert len(loaded.courses) == len(dataset.courses)
    assert len(loaded.offerings) == len(dataset.offerings)


def test_cli_populates_data_directory(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    assert main(["--data-dir", str(data_dir), "--seed", "42"]) == 0
    for name in ("base", "scaled_50", "scaled_150"):
        assert (data_dir / name / "courses.csv").is_file()
        assert (data_dir / name / "config.json").is_file()
    assert (data_dir / "data_description.md").is_file()
