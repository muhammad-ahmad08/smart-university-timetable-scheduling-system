# Spec 1: Core Data Models, Synthetic Dataset Generator & Validation Loader

- **Module Path:** `timetabler/data/`
- **Target Timeline:** Week 1, Days 1–5
- **Dependencies:** `pydantic>=2.0`, `pandas>=2.0`, `numpy>=1.24`, `pytest` (Zero forbidden solver libraries)

---

## 1. Objective & Scope
Build the foundational data ingestion, validation, synthetic generation, and dataset scaling layer. This module reads messy departmental CSV/JSON files, normalizes dirty inputs, runs multi-pass structural and mathematical feasibility checks, and outputs a clean, immutable `Dataset` object for Spec 2.

---

## 2. File Structure

```text
timetabler/data/
├── __init__.py                  # Exports load_dataset, generate_base_dataset, scale_dataset, Dataset
├── schemas.py                   # Pydantic v2 models for all entities, config, and validation messages
├── loader.py                    # CSV/ZIP ingestion, dirty-value normalization, multi-pass validator
├── generator.py                 # Deterministic synthetic base dataset generator + 50/100/150% scaler
└── exporter.py                  # Saves Dataset objects back to CSV/JSON folders + data_description.md
tests/
├── test_loader.py               # Tests dirty data, 5-defect detection, feasibility pre-checks
└── test_no_forbidden_imports.py # Static AST check ensuring zero banned solver imports
```

---

## 3. Data Schemas (`timetabler/data/schemas.py`)

Use Pydantic v2 `BaseModel` with `frozen=True` on validated domain models.

### 3.1 Configuration (`TimetableConfig`)
Loaded from `config.json`:

```python
class TimetableConfig(BaseModel):
    days: list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    slots_per_day: int = 6
    slot_labels: list[str] = [
        "08:30-09:30", "09:30-10:30", "10:30-11:30",
        "11:30-12:30", "13:30-14:30", "14:30-15:30"
    ]
    # Flat slot indices (0..29). Example: Friday (day=4), period 3 -> 4*6 + 3 = 27
    friday_break_slots: list[int] = [27]
    friday_break_is_hard: bool = False  # Toggleable based on Mr. Haroon's rule
    reserved_blocks: list[int] = []     # Departmental CSP hours / weekly events
    weights: dict[str, float] = {
        "S1": 10.0, "S2": 8.0, "S3": 8.0, "S4": 5.0, "S5": 4.0,
        "S6": 5.0, "S7": 2.0, "S8": 20.0, "S9": 15.0, "S10": 6.0, "S11": 2.0
    }
    hard_weight: float = 1000.0
```

### 3.2 Core Entities
1. **`Course`**:
   - `course_id: str` (PK, e.g., `"CS-301"`)
   - `title: str`
   - `credit_hours: int` (`1 <= credit_hours <= 4`)
   - `type: Literal["lecture", "lab"]`
   - `weekly_contact_slots: int` (If omitted/blank in CSV, defaults to `credit_hours`)
   - `session_pattern: str` (e.g., `"1+1+1"` for 3-credit theory, `"3"` for 3-credit lab; inferred if blank)
   - `is_elective: bool = False`
   - `elective_group: str | None = None`

2. **`Section`**:
   - `section_id: str` (PK, e.g., `"BSCS-5A"`)
   - `program: str` (e.g., `"BSCS"`)
   - `semester: int` (`1 <= semester <= 8`)
   - `size: int` (`size > 0`, typically `25` or `50`)
   - `home_building: str = "Main"`

3. **`Teacher`**:
   - `teacher_id: str` (PK, anonymized e.g., `"T-001"`)
   - `name: str` (Anonymized display label e.g., `"Faculty 01"`)
   - `rank: Literal["junior", "senior"] = "junior"` (Used strictly for fairness analytics in Spec 7)
   - `employment: Literal["full_time", "part_time"] = "full_time"`
   - `max_daily_slots: int = 4`
   - `max_weekly_slots: int = 12`

4. **`TeacherAvailability`**:
   - `teacher_id: str` (FK -> `Teacher`)
   - `day: str` (Must exist in `config.days`)
   - `slot: int` (`0 <= slot < config.slots_per_day`)
   - `status: Literal["blocked", "available", "preferred", "avoid"]`

5. **`Room`**:
   - `room_id: str` (PK, e.g., `"R-101"`, `"LAB-01"`)
   - `type: Literal["lecture", "lab"]`
   - `capacity: int` (`capacity > 0`)
   - `building: str = "Main"`
   - `closed_slots: list[int] = []` (Flat slot indices where room is unavailable)

6. **`Offering`** (Weekly teaching assignment):
   - `offering_id: str` (PK, e.g., `"OFF-001"`)
   - `course_id: str` (FK -> `Course`)
   - `section_ids: list[str]` (1 section normally; 2+ sections separated by `;` in CSV for shared electives)
   - `teacher_id: str` (FK -> `Teacher`)

7. **`StudentDemand`** (Optional soft rule S10):
   - `demand_id: str`
   - `section_id: str` (FK -> `Section`)
   - `rule_type: Literal["no_first_slot", "no_last_slot", "free_day"]`
   - `target_day: str | None = None`
   - `weight: float = 1.0`

### 3.3 Validation Output & Bundle

```python
class ValidationIssue(BaseModel):
    level: Literal["ERROR", "WARN", "INFO"]
    code: str               # e.g., "E_DUPLICATE_ID", "E_TEACHER_OVERLOAD", "W_MISSING_PREFS"
    file: str               # Source CSV filename
    row: int | None         # 1-based CSV row number (None for cross-table checks)
    field: str | None
    entity_id: str | None
    message: str
    suggested_fix: str

class ValidationReport(BaseModel):
    issues: list[ValidationIssue]
    error_count: int
    warn_count: int
    info_count: int
    is_valid: bool          # True iff error_count == 0
    stats: dict[str, Any]   # Demanded vs available slot totals, utilization ratios

class Dataset(BaseModel):
    config: TimetableConfig
    courses: dict[str, Course]
    sections: dict[str, Section]
    teachers: dict[str, Teacher]
    availability: dict[tuple[str, int], Literal["blocked", "available", "preferred", "avoid"]]
    rooms: dict[str, Room]
    offerings: list[Offering]
    student_demands: list[StudentDemand]
```

---

## 4. Multi-Pass Loader & Validation Rules (`timetabler/data/loader.py`)

**Public Signature:**

```python
def load_dataset(source: str | Path) -> tuple[Dataset | None, ValidationReport]:
```

*(Accepts either a directory path containing CSVs + `config.json` or a `.zip` archive.)*

### Pass 1: Ingestion & Normalization
- Strip leading/trailing whitespace on all string columns and headers.
- Normalize case on enum fields (`" LAB "` -> `"lab"`, `"Full-Time"` -> `"full_time"`). Log an `INFO` issue whenever auto-normalization occurs.
- Parse semicolon-delimited lists (`"BSCS-5A;BSCS-5B"` -> `["BSCS-5A", "BSCS-5B"]`).

### Pass 2: Schema & Referential Integrity
- **Duplicate Primary Keys:** Any duplicate `course_id`, `section_id`, `teacher_id`, `room_id`, or `offering_id` -> `ERROR` (`E_DUPLICATE_ID`).
- **Dangling Foreign Keys:** `offering.course_id`, `offering.teacher_id`, any ID in `offering.section_ids`, or `availability.teacher_id` missing from parent table -> `ERROR` (`E_ORPHAN_FK`).
- **Invalid Numeric Ranges:** `credit_hours < 1`, `size <= 0`, `capacity <= 0` -> `ERROR` (`E_INVALID_VALUE`).
- **Defaulting Missing Availability:** Any `(teacher_id, flat_slot)` pair absent from `teacher_availability.csv` defaults to `"available"`. If a teacher has zero rows in `teacher_availability.csv`, emit `INFO` (`I_NO_PREFERENCES`).

### Pass 3: Mathematical & Structural Feasibility Pre-Checks
Run all checks without short-circuiting so the user sees **every** error in one pass:

1. **Teacher Slot Demand vs. Availability:**
   - Calculate `demanded_slots(t)` = sum of `weekly_contact_slots` across all offerings assigned to teacher `t`.
   - Calculate `avail_slots(t)` = count of slots where status != `"blocked"`.
   - If `demanded_slots(t) > avail_slots(t)` -> `ERROR` (`E_TEACHER_OVERLOAD`).
   - If `demanded_slots(t) > t.max_weekly_slots` -> `WARN` (`W_EXCEEDS_MAX_WEEKLY`).
   - If `avail_slots(t) < 2 * demanded_slots(t)` -> `WARN` (`W_TIGHT_AVAILABILITY`).

2. **Section Slot Demand:**
   - For each section `s`, sum `weekly_contact_slots` of all offerings containing `s` (including shared electives).
   - If `demanded_slots(s) > total_weekly_slots` -> `ERROR` (`E_SECTION_OVERLOAD`).

3. **Room Type & Capacity Existence:**
   - For every offering `o` with combined audience `A = sum(section.size for s in o.section_ids)`:
   - Verify at least one room `r` exists with `r.type == course.type` and `r.capacity >= A`. If none exists -> `ERROR` (`E_NO_SUITABLE_ROOM`).
   - If fewer than 2 suitable rooms exist -> `WARN` (`W_SCARCE_ROOMS`).

4. **3-Credit Lab Consecutive Block Existence:**
   - For every lab course requiring a 3-slot block, verify that at least one day has 3 consecutive non-hard-blocked slots. If not -> `ERROR` (`E_NO_LAB_BLOCK`).

5. **Global Supply vs. Demand:**
   - Compare total weekly lecture slots demanded vs. `(num_lecture_rooms * slots_per_week)` and total lab slots demanded vs. `(num_lab_rooms * slots_per_week)`. Emit `ERROR` (`E_GLOBAL_CAPACITY`) if demand > 100% supply, or `WARN` (`W_HIGH_UTILIZATION`) if > 85%.

---

## 5. Synthetic Dataset Generator & Scaler (`timetabler/data/generator.py`)

### 5.1 Base Dataset Generator

```python
def generate_base_dataset(seed: int = 42) -> Dataset:
```

Must deterministically generate a realistic, anonymized dataset meeting all assignment minimums:
- **Courses (`105` total):** ~75 theory courses (`3` credit hours, `1+1+1` pattern) and ~30 lab courses (`1` or `3` credit hours, `1` or `3` consecutive slots). Includes 4 `elective_group` clusters.
- **Sections (`16` total):** 8 semesters x 2 sections (mix of size `25` and size `50`).
- **Teachers (`36` total):** Mix of `senior` (12) and `junior` (24); 30 `full_time` and 6 `part_time`.
- **Rooms (`13` total):** `8` lecture halls (four capacity-55, four capacity-30) and `5` computer/hardware labs (three capacity-55, two capacity-30).
- **Deliberate Real-World Imperfections:**
  - 20% of teachers have zero preference rows (missing preferences).
  - 6 part-time teachers have only 2–3 available days per week.
  - 5 full-time teachers have `blocked` windows for MS/PhD classes or administrative duties.
  - 4 shared electives combine two sections (audience = 50, requiring capacity-55 rooms).
  - Guaranteed to pass `load_dataset()` with `error_count == 0` and realistic utilization (~65–75%).

### 5.2 Dataset Scaler (for Task 4 Scalability Experiments)

```python
def scale_dataset(base: Dataset, factor: float, seed: int = 42) -> Dataset:
```

- Supports `factor in {0.5, 1.0, 1.5}` (50%, 100%, 150% problem sizes).
- Scales sections, courses, offerings, teachers, and rooms proportionally (`round(count * factor)`) while preserving room-type ratios and keeping global slot utilization within +/- 5% of the base dataset so scalability tests measure algorithmic scaling rather than accidental infeasibility.
- Must pass validation with `error_count == 0`.

---

## 6. Acceptance Criteria & Unit Tests

1. **`tests/test_no_forbidden_imports.py`:** Parses all `.py` files under `timetabler/` using Python's `ast` module and fails if any forbidden solver library (`ortools`, `pulp`, `deap`, `pymoo`, `simanneal`, `python-constraint`, `optuna`, `z3`) is imported.
2. **`tests/test_loader.py`:**
   - Injects 5 specific defects (duplicate ID, orphan teacher FK, negative credit hours, teacher slot overload, lab course with no lab rooms) into a test CSV bundle and asserts `load_dataset()` returns `is_valid == False` and reports all 5 exact error codes and row numbers.
   - Verifies `generate_base_dataset(seed=42)` and `scale_dataset(..., factor)` for `0.5`, `1.0`, and `1.5` all pass validation with `error_count == 0`.
   - Verifies determinism: identical seeds produce identical exported CSVs.
3. **CLI Command:** Running `python -m timetabler.data.generator` populates `data/base/`, `data/scaled_50/`, `data/scaled_150/`, and writes `data/data_description.md`.
