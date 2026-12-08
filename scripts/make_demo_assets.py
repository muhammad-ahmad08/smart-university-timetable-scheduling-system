"""Create the clean and deliberately defective upload bundles for Spec 6."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from timetabler.data import export_dataset, generate_base_dataset

DATA_DIR = ROOT / "data"


def _zip_directory(directory: Path, target: Path) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name != "data_description.md":
                archive.write(path, path.name)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_demo_assets() -> tuple[Path, Path]:
    """Write ``demo_defects.zip`` and ``demo_fixed.zip`` under ``data/``."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="timetabler-demo-") as temp:
        root = Path(temp)
        clean = root / "clean"
        defective = root / "defective"
        export_dataset(generate_base_dataset(seed=42), clean)
        for source in clean.iterdir():
            if source.is_file():
                (defective / source.name).parent.mkdir(parents=True, exist_ok=True)
                (defective / source.name).write_bytes(source.read_bytes())

        # Duplicate ID defect: append a duplicate room row.
        room_fields, rooms = _read_csv(defective / "rooms.csv")
        rooms.append(dict(rooms[0]))
        _write_csv(defective / "rooms.csv", room_fields, rooms)

        # Orphan teacher FK: append an offering with a missing teacher.
        fields, offerings = _read_csv(defective / "offerings.csv")
        orphan = dict(offerings[0])
        orphan.update(offering_id="DEMO-ORPHAN", teacher_id="NO-SUCH-TEACHER")
        offerings.append(orphan)
        _write_csv(defective / "offerings.csv", fields, offerings)

        # Negative credit hours.
        course_fields, courses = _read_csv(defective / "courses.csv")
        invalid_course = dict(courses[0])
        invalid_course.update(course_id="DEMO-NEGATIVE-CREDIT", credit_hours="-1")
        courses.append(invalid_course)
        _write_csv(defective / "courses.csv", course_fields, courses)

        # Teacher slot overload: mark every slot for one used teacher as blocked.
        fields, teachers = _read_csv(defective / "teachers.csv")
        fields_a, availability = _read_csv(defective / "teacher_availability.csv")
        used_teacher = offerings[0]["teacher_id"]
        config = json.loads((defective / "config.json").read_text(encoding="utf-8"))
        days = config["days"]
        replaced: set[tuple[str, str, str]] = set()
        for row in availability:
            if row["teacher_id"] == used_teacher:
                row["status"] = "blocked"
                replaced.add((row["teacher_id"], row["day"], row["slot"]))
        for day in days:
            for period in range(config["slots_per_day"]):
                key = (used_teacher, day, str(period))
                if key not in replaced:
                    availability.append({"teacher_id": used_teacher, "day": day, "slot": str(period), "status": "blocked"})
        _write_csv(defective / "teacher_availability.csv", fields_a, availability)

        # Leave one lab course in the catalogue but remove its room type. Other
        # lab courses are treated as theory in this demo so the validator shows
        # one focused no-suitable-room issue rather than a cascade for every
        # lab offering in the base dataset.
        lab_courses = [row for row in courses if row.get("type") == "lab"]
        if not lab_courses:
            raise ValueError("base dataset did not contain a lab course")
        for row in lab_courses[1:]:
            row["type"] = "lecture"
        _write_csv(defective / "courses.csv", course_fields, courses)

        # Lab feasibility defect: no room remains with the lab type.
        for row in rooms:
            if row.get("type") == "lab":
                row["type"] = "lecture"
        _write_csv(defective / "rooms.csv", room_fields, rooms)

        clean_zip = DATA_DIR / "demo_fixed.zip"
        defect_zip = DATA_DIR / "demo_defects.zip"
        _zip_directory(clean, clean_zip)
        _zip_directory(defective, defect_zip)
    return defect_zip, clean_zip


if __name__ == "__main__":
    defects, fixed = make_demo_assets()
    print(f"Created {defects} and {fixed}")
