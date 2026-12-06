"""Deterministic synthetic dataset generator and 50/100/150% scaler.

The generator builds the dataset from counts rather than hand-written rows so
that the same logic can produce the base dataset and the scaled variants used
by the scalability experiments.  Every random choice comes from a local
``random.Random(seed)``; importing this module never touches global state.
"""

from __future__ import annotations

import argparse
import math
import random
import string
from pathlib import Path

from .exporter import export_dataset, render_data_description
from .loader import load_dataset
from .schemas import (
    Course,
    Dataset,
    Offering,
    Room,
    Section,
    StudentDemand,
    Teacher,
    TimetableConfig,
)


def _round_half_up(value: float) -> int:
    """Round to the nearest integer with halves going up (6.5 -> 7)."""

    return int(math.floor(value + 0.5))


def _make_sections(section_count: int) -> dict[str, Section]:
    if section_count < 1:
        raise ValueError("section_count must be positive")

    base_per_semester, remainder = divmod(section_count, 8)
    sections: dict[str, Section] = {}
    for semester in range(1, 9):
        count = base_per_semester + (1 if semester <= remainder else 0)
        for position in range(count):
            suffix = string.ascii_uppercase[position]
            section_id = f"BSCS-{semester}{suffix}"
            # Keep a realistic 25/50 mix while ensuring shared electives
            # (two 25-student sections) always have enough candidates.
            if position == 1 and semester <= 4:
                size = 50
            else:
                size = 25
            sections[section_id] = Section(
                section_id=section_id,
                program="BSCS",
                semester=semester,
                size=size,
                home_building="Main" if size == 50 else "CS",
            )
    return sections


def _make_rooms(lecture_count: int, lab_count: int) -> dict[str, Room]:
    if lecture_count < 0 or lab_count < 0:
        raise ValueError("room counts cannot be negative")
    rooms: dict[str, Room] = {}

    def capacities(count: int) -> tuple[int, int]:
        if count <= 0:
            return 0, 0
        cap55 = max(1, _round_half_up(count / 2))
        return cap55, count - cap55

    lecture_cap55, lecture_cap30 = capacities(lecture_count)
    for index in range(lecture_count):
        room_id = f"R-{101 + index:03d}"
        rooms[room_id] = Room(
            room_id=room_id,
            type="lecture",
            capacity=55 if index < lecture_cap55 else 30,
            building="Main",
        )
    lab_cap55, lab_cap30 = capacities(lab_count)
    for index in range(lab_count):
        room_id = f"LAB-{index + 1:02d}"
        rooms[room_id] = Room(
            room_id=room_id,
            type="lab",
            capacity=55 if index < lab_cap55 else 30,
            building="CS",
        )
    return rooms


def _make_teachers(teacher_count: int) -> dict[str, Teacher]:
    if teacher_count < 1:
        raise ValueError("teacher_count must be positive")
    senior_count = min(teacher_count, _round_half_up(teacher_count / 3))
    full_time_count = min(teacher_count, _round_half_up(teacher_count * 5 / 6))
    teachers: dict[str, Teacher] = {}
    for index in range(teacher_count):
        teacher_id = f"T-{index + 1:03d}"
        teachers[teacher_id] = Teacher(
            teacher_id=teacher_id,
            name=f"Faculty {index + 1:02d}",
            rank="senior" if index < senior_count else "junior",
            employment="full_time" if index < full_time_count else "part_time",
            max_daily_slots=4,
            max_weekly_slots=12 if index < full_time_count else 6,
        )
    return teachers


def _make_availability(
    config: TimetableConfig,
    teachers: dict[str, Teacher],
    rng: random.Random,
) -> dict[tuple[str, int], str]:
    """Create realistic but deliberately imperfect teacher availability."""

    availability: dict[tuple[str, int], str] = {}
    valid_days = list(range(len(config.days)))
    if not valid_days:
        return availability

    def add(teacher_id: str, day: int, period: int, status: str) -> None:
        if day not in valid_days or not 0 <= period < config.slots_per_day:
            return
        key = (teacher_id, config.flat_slot(day, period))
        # Never let a preference overwrite a hard block.
        if status == "blocked" or key not in availability:
            availability[key] = status

    def add_preference(teacher_id: str, status: str) -> None:
        for _ in range(20):
            flat_slot = rng.randrange(config.total_slots)
            day, period = config.day_period(flat_slot)
            key = (teacher_id, flat_slot)
            if availability.get(key) == "blocked":
                continue
            add(teacher_id, day, period, status)
            return

    full_time = sorted(
        (teacher for teacher in teachers.values() if teacher.employment == "full_time"),
        key=lambda teacher: teacher.teacher_id,
    )
    part_time = sorted(
        (teacher for teacher in teachers.values() if teacher.employment == "part_time"),
        key=lambda teacher: teacher.teacher_id,
    )

    no_pref_count = min(len(full_time), _round_half_up(len(teachers) * 0.20))
    no_pref_ids = {teacher.teacher_id for teacher in full_time[:no_pref_count]}
    blocked_candidates = [
        teacher for teacher in full_time if teacher.teacher_id not in no_pref_ids
    ]
    blocked_count = min(
        len(blocked_candidates),
        _round_half_up(len(teachers) * (5 / 36)),
    )
    blocked_ids = {
        teacher.teacher_id for teacher in blocked_candidates[:blocked_count]
    }

    # 5 full-time teachers have MS/PhD or administrative windows.
    blocked_pattern = [(2, 0), (2, 1), (4, 2)]
    for teacher_id in sorted(blocked_ids):
        for day, period in blocked_pattern:
            add(teacher_id, day, period, "blocked")
        add_preference(teacher_id, "preferred")
        add_preference(teacher_id, "avoid")

    # Other full-time teachers get a couple of soft preferences.
    for teacher in full_time:
        if teacher.teacher_id in no_pref_ids or teacher.teacher_id in blocked_ids:
            continue
        add_preference(teacher.teacher_id, "preferred")
        add_preference(teacher.teacher_id, "avoid")

    # Part-time faculty are only on campus for 2-3 days.
    day_patterns = [
        [0, 1],
        [2, 3],
        [0, 2, 4],
        [1, 3],
        [0, 1, 2],
        [3, 4],
    ]
    for index, teacher in enumerate(part_time):
        available_days = [
            day for day in day_patterns[index % len(day_patterns)] if day in valid_days
        ]
        if len(available_days) < 2:
            available_days = valid_days[:2]
        available_set = set(available_days)
        for day in valid_days:
            if day in available_set:
                continue
            for period in range(config.slots_per_day):
                add(teacher.teacher_id, day, period, "blocked")
        add_preference(teacher.teacher_id, "preferred")
        add_preference(teacher.teacher_id, "avoid")

    return availability


def _make_courses(
    theory_count: int,
    lab_count: int,
    elective_count: int,
) -> dict[str, Course]:
    if theory_count < 1:
        raise ValueError("theory_count must be positive")
    if lab_count < 0:
        raise ValueError("lab_count cannot be negative")
    elective_count = max(0, min(elective_count, theory_count))

    courses: dict[str, Course] = {}
    for index in range(1, theory_count + 1):
        course_id = f"CS-{100 + index:03d}"
        is_elective = index <= elective_count
        courses[course_id] = Course(
            course_id=course_id,
            title=(
                f"Elective {index}" if is_elective else f"Theory Course {index}"
            ),
            credit_hours=3,
            type="lecture",
            weekly_contact_slots=3,
            session_pattern="1+1+1",
            is_elective=is_elective,
            elective_group=f"ELEC-{index}" if is_elective else None,
        )

    lab_three_credit = _round_half_up(lab_count / 2)
    for index in range(1, lab_count + 1):
        course_id = f"CS-{200 + index:03d}L"
        is_three_credit = index <= lab_three_credit
        courses[course_id] = Course(
            course_id=course_id,
            title=f"Laboratory {index}",
            credit_hours=3 if is_three_credit else 1,
            type="lab",
            weekly_contact_slots=3 if is_three_credit else 1,
            session_pattern="3" if is_three_credit else "1",
        )
    return courses


def _assign_sections(
    courses: dict[str, Course],
    sections: dict[str, Section],
    elective_count: int,
    rng: random.Random,
) -> list[tuple[str, list[str]]]:
    """Assign each course to a section, balancing weekly slot load."""

    section_list = sorted(sections.values(), key=lambda section: section.section_id)
    if not section_list:
        raise ValueError("at least one section is required")

    load = {section.section_id: 0 for section in section_list}
    offerings: list[tuple[str, list[str]]] = []

    size25 = [section for section in section_list if section.size == 25]
    elective_courses = [
        course
        for course in (courses[key] for key in sorted(courses))
        if course.is_elective
    ][:elective_count]

    for index, course in enumerate(elective_courses):
        first = size25[2 * index]
        second = size25[2 * index + 1]
        section_ids = [first.section_id, second.section_id]
        offerings.append((course.course_id, section_ids))
        for section_id in section_ids:
            load[section_id] += course.weekly_contact_slots

    remaining = [
        course
        for course in (courses[key] for key in sorted(courses))
        if not course.is_elective
    ]
    rng.shuffle(remaining)
    for course in remaining:
        target = min(section_list, key=lambda section: (load[section.section_id], section.section_id))
        offerings.append((course.course_id, [target.section_id]))
        load[target.section_id] += course.weekly_contact_slots

    offerings.sort(key=lambda item: item[0])
    return offerings


def _assign_teachers(
    offerings: list[tuple[str, list[str]]],
    courses: dict[str, Course],
    teachers: dict[str, Teacher],
    availability: dict[tuple[str, int], str],
    config: TimetableConfig,
) -> list[Offering]:
    """Assign teachers so part-time and full-time loads stay within limits."""

    def available_slots(teacher_id: str) -> int:
        return sum(
            1
            for slot in range(config.total_slots)
            if availability.get((teacher_id, slot), "available") != "blocked"
        )

    full_time = sorted(
        (teacher for teacher in teachers.values() if teacher.employment == "full_time"),
        key=lambda teacher: teacher.teacher_id,
    )
    part_time = sorted(
        (teacher for teacher in teachers.values() if teacher.employment == "part_time"),
        key=lambda teacher: teacher.teacher_id,
    )
    if not full_time and not part_time:
        raise ValueError("at least one teacher is required")

    assignments: list[str | None] = [None] * len(offerings)
    remaining = list(range(len(offerings)))

    # Give each part-time teacher up to their weekly limit, preferring
    # 3-slot theory offerings so their 6-slot cap is used cleanly.
    for teacher in part_time:
        load = 0
        while load < teacher.max_weekly_slots:
            candidates = sorted(
                remaining,
                key=lambda index: (
                    -courses[offerings[index][0]].weekly_contact_slots,
                    offerings[index][0],
                ),
            )
            chosen: int | None = None
            for index in candidates:
                slots = courses[offerings[index][0]].weekly_contact_slots
                if load + slots <= teacher.max_weekly_slots and load + slots <= available_slots(
                    teacher.teacher_id
                ):
                    chosen = index
                    break
            if chosen is None:
                break
            assignments[chosen] = teacher.teacher_id
            load += courses[offerings[chosen][0]].weekly_contact_slots
            remaining.remove(chosen)

    # Distribute the rest over full-time teachers, least-loaded first.
    full_time_load = {teacher.teacher_id: 0 for teacher in full_time}
    for index in remaining:
        slots = courses[offerings[index][0]].weekly_contact_slots
        eligible = [
            teacher
            for teacher in full_time
            if full_time_load[teacher.teacher_id] + slots <= teacher.max_weekly_slots
            and full_time_load[teacher.teacher_id] + slots
            <= available_slots(teacher.teacher_id)
        ]
        if not eligible:
            eligible = full_time
        if not eligible:
            raise ValueError("no full-time teacher is available for remaining offerings")
        teacher = min(
            eligible,
            key=lambda item: (full_time_load[item.teacher_id], item.teacher_id),
        )
        assignments[index] = teacher.teacher_id
        full_time_load[teacher.teacher_id] += slots

    if any(teacher_id is None for teacher_id in assignments):
        raise ValueError("some offerings could not be assigned a teacher")

    result: list[Offering] = []
    for index, (course_id, section_ids) in enumerate(offerings):
        result.append(
            Offering(
                offering_id=f"OFF-{index + 1:03d}",
                course_id=course_id,
                section_ids=section_ids,
                teacher_id=assignments[index],  # type: ignore[arg-type]
            )
        )
    return result


def _make_student_demands(
    sections: dict[str, Section],
    config: TimetableConfig,
    demand_count: int,
) -> list[StudentDemand]:
    section_list = sorted(sections.values(), key=lambda section: section.section_id)
    demand_count = max(0, min(demand_count, len(section_list)))
    rules = ["no_first_slot", "no_last_slot", "free_day"]
    demands: list[StudentDemand] = []
    for index in range(demand_count):
        rule = rules[index % len(rules)]
        target_day = config.days[index % len(config.days)] if rule == "free_day" else None
        demands.append(
            StudentDemand(
                demand_id=f"D-{index + 1:03d}",
                section_id=section_list[index].section_id,
                rule_type=rule,  # type: ignore[arg-type]
                target_day=target_day,
                weight=1.0,
            )
        )
    return demands


def _build_dataset(
    *,
    config: TimetableConfig,
    seed: int,
    theory_count: int,
    lab_count: int,
    elective_count: int,
    section_count: int,
    teacher_count: int,
    lecture_room_count: int,
    lab_room_count: int,
) -> Dataset:
    rng = random.Random(seed)

    sections = _make_sections(section_count)
    size25_count = sum(1 for section in sections.values() if section.size == 25)
    elective_count = max(0, min(elective_count, theory_count, size25_count // 2))

    courses = _make_courses(theory_count, lab_count, elective_count)
    teachers = _make_teachers(teacher_count)
    rooms = _make_rooms(lecture_room_count, lab_room_count)
    availability = _make_availability(config, teachers, rng)

    offering_specs = _assign_sections(courses, sections, elective_count, rng)
    offerings = _assign_teachers(
        offering_specs, courses, teachers, availability, config
    )
    student_demands = _make_student_demands(
        sections,
        config,
        _round_half_up(8 * (section_count / 16)) if section_count else 0,
    )

    return Dataset(
        config=config,
        courses=courses,
        sections=sections,
        teachers=teachers,
        availability=availability,  # type: ignore[arg-type]
        rooms=rooms,
        offerings=offerings,
        student_demands=student_demands,
    )


def generate_base_dataset(seed: int = 42) -> Dataset:
    """Generate the deterministic 105-course base dataset described by Spec 1."""

    return _build_dataset(
        config=TimetableConfig(),
        seed=seed,
        theory_count=75,
        lab_count=30,
        elective_count=4,
        section_count=16,
        teacher_count=36,
        lecture_room_count=8,
        lab_room_count=5,
    )


def scale_dataset(base: Dataset, factor: float, seed: int = 42) -> Dataset:
    """Scale ``base`` to 50%, 100% or 150% of its problem size.

    The scaled dataset reuses the base configuration and regenerates a
    proportional number of courses, sections, teachers and rooms.  Counts are
    rounded half-up so that 0.5 * 13 rooms becomes 7 rather than 6, keeping
    room utilisation within roughly five percentage points of the base.
    """

    if factor not in {0.5, 1.0, 1.5}:
        raise ValueError("factor must be one of 0.5, 1.0 or 1.5")
    if factor == 1.0:
        return base.model_copy(deep=True)

    theory_count = sum(
        1 for course in base.courses.values() if course.type == "lecture"
    )
    lab_count = sum(1 for course in base.courses.values() if course.type == "lab")
    elective_count = sum(
        1 for course in base.courses.values() if course.is_elective
    )
    section_count = len(base.sections)
    teacher_count = len(base.teachers)
    lecture_room_count = sum(
        1 for room in base.rooms.values() if room.type == "lecture"
    )
    lab_room_count = sum(1 for room in base.rooms.values() if room.type == "lab")

    scaled_theory = max(1, _round_half_up(theory_count * factor))
    scaled_lab = max(0, _round_half_up(lab_count * factor))
    scaled_electives = max(0, _round_half_up(elective_count * factor))
    scaled_sections = max(1, _round_half_up(section_count * factor))
    scaled_teachers = max(1, _round_half_up(teacher_count * factor))
    scaled_lecture_rooms = max(1, _round_half_up(lecture_room_count * factor))
    scaled_lab_rooms = max(
        1 if scaled_lab > 0 else 0,
        _round_half_up(lab_room_count * factor),
    )

    return _build_dataset(
        config=base.config,
        seed=seed,
        theory_count=scaled_theory,
        lab_count=scaled_lab,
        elective_count=scaled_electives,
        section_count=scaled_sections,
        teacher_count=scaled_teachers,
        lecture_room_count=scaled_lecture_rooms,
        lab_room_count=scaled_lab_rooms,
    )


def _write_collection_description(
    datasets: dict[str, Dataset], path: Path, *, seed: int
) -> None:
    lines = [
        "# Dataset Description",
        "",
        "This directory contains the synthetic, anonymized datasets used by the "
        f"timetable project. All three variants are generated deterministically "
        f"from seed {seed} by `python -m timetabler.data.generator`.",
        "",
        "| Dataset | Courses | Sections | Teachers | Rooms | Offerings |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, dataset in datasets.items():
        lines.append(
            f"| `{name}` | {len(dataset.courses)} | {len(dataset.sections)} | "
            f"{len(dataset.teachers)} | {len(dataset.rooms)} | "
            f"{len(dataset.offerings)} |"
        )
    lines.append("")
    for name, dataset in datasets.items():
        lines.append("---")
        lines.append("")
        lines.append(render_data_description(dataset, title=f"{name} dataset"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the base, 50% and 150% timetable datasets."
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="output directory (default: ./data)",
    )
    args = parser.parse_args(argv)

    base = generate_base_dataset(seed=args.seed)
    datasets = {
        "base": base,
        "scaled_50": scale_dataset(base, 0.5, seed=args.seed),
        "scaled_150": scale_dataset(base, 1.5, seed=args.seed),
    }

    for name, dataset in datasets.items():
        target = args.data_dir / name
        export_dataset(dataset, target)
        loaded, report = load_dataset(target)
        if loaded is None or not report.is_valid:
            print(f"[FAIL] {name}: validation failed")
            for issue in report.issues:
                print(f"  {issue.level} {issue.code}: {issue.message}")
            return 1
        summary = {
            "courses": len(dataset.courses),
            "sections": len(dataset.sections),
            "teachers": len(dataset.teachers),
            "rooms": len(dataset.rooms),
            "offerings": len(dataset.offerings),
        }
        print(
            f"[OK] {name}: "
            + ", ".join(f"{key}={value}" for key, value in summary.items())
            + f" (warnings={report.warn_count}, infos={report.info_count})"
        )

    _write_collection_description(
        datasets, args.data_dir / "data_description.md", seed=args.seed
    )
    print(f"Wrote {args.data_dir / 'data_description.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
