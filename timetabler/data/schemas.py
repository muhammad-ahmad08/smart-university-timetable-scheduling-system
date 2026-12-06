"""Pydantic v2 schemas for the timetable data layer.

All domain models are frozen: once a :class:`Dataset` has been validated it is
safe to share between the loader, the future constraint engine and the solvers
without any component mutating it accidentally.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AvailabilityStatus = Literal["blocked", "available", "preferred", "avoid"]
CourseType = Literal["lecture", "lab"]
RoomType = Literal["lecture", "lab"]
TeacherRank = Literal["junior", "senior"]
EmploymentType = Literal["full_time", "part_time"]
IssueLevel = Literal["ERROR", "WARN", "INFO"]
DemandRule = Literal["no_first_slot", "no_last_slot", "free_day"]

DEFAULT_DAYS: list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri"]
DEFAULT_SLOT_LABELS: list[str] = [
    "08:30-09:30",
    "09:30-10:30",
    "10:30-11:30",
    "11:30-12:30",
    "13:30-14:30",
    "14:30-15:30",
]
DEFAULT_WEIGHTS: dict[str, float] = {
    "S1": 10.0,
    "S2": 8.0,
    "S3": 8.0,
    "S4": 5.0,
    "S5": 4.0,
    "S6": 5.0,
    "S7": 2.0,
    "S8": 20.0,
    "S9": 15.0,
    "S10": 6.0,
    "S11": 2.0,
}

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class TimetableConfig(BaseModel):
    """Weekly slot structure and objective weights (loaded from ``config.json``)."""

    model_config = _FROZEN

    days: list[str] = Field(default_factory=lambda: list(DEFAULT_DAYS))
    slots_per_day: int = 6
    slot_labels: list[str] = Field(default_factory=lambda: list(DEFAULT_SLOT_LABELS))
    friday_break_slots: list[int] = Field(default_factory=lambda: [27])
    friday_break_is_hard: bool = False
    reserved_blocks: list[int] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    hard_weight: float = 1000.0

    @field_validator("days")
    @classmethod
    def _validate_days(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one teaching day is required")
        if len(set(value)) != len(value):
            raise ValueError("teaching day names must be unique")
        return value

    @field_validator("slots_per_day")
    @classmethod
    def _validate_slots_per_day(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("slots_per_day must be positive")
        return value

    @model_validator(mode="after")
    def _validate_slot_geometry(self) -> "TimetableConfig":
        if len(self.slot_labels) != self.slots_per_day:
            raise ValueError("slot_labels must contain exactly slots_per_day entries")
        total = self.total_slots
        for slot in [*self.friday_break_slots, *self.reserved_blocks]:
            if not 0 <= slot < total:
                raise ValueError(f"flat slot {slot} is outside 0..{total - 1}")
        if self.hard_weight <= 0:
            raise ValueError("hard_weight must be positive")
        if any(weight < 0 for weight in self.weights.values()):
            raise ValueError("soft-constraint weights cannot be negative")
        return self

    @property
    def total_slots(self) -> int:
        """Number of flat weekly slots (``len(days) * slots_per_day``)."""

        return len(self.days) * self.slots_per_day

    def flat_slot(self, day: str | int, period: int) -> int:
        """Convert a ``(day, period)`` pair to a flat slot index."""

        if isinstance(day, int):
            day_index = day
        else:
            try:
                day_index = self.days.index(day)
            except ValueError as exc:
                raise ValueError(f"unknown day {day!r}") from exc
        if not 0 <= day_index < len(self.days):
            raise ValueError(f"day index {day_index} is out of range")
        if not 0 <= period < self.slots_per_day:
            raise ValueError(f"period {period} is out of range")
        return day_index * self.slots_per_day + period

    def day_period(self, flat_slot: int) -> tuple[int, int]:
        """Split a flat slot index into ``(day_index, period)``."""

        if not 0 <= flat_slot < self.total_slots:
            raise ValueError(f"flat slot {flat_slot} is out of range")
        return divmod(flat_slot, self.slots_per_day)

    def day_name(self, flat_slot: int) -> str:
        """Return the day name for a flat slot index."""

        day_index, _ = self.day_period(flat_slot)
        return self.days[day_index]


class Course(BaseModel):
    """A catalogue course; one course can expand into several schedulable events."""

    model_config = _FROZEN

    course_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    credit_hours: int = Field(ge=1, le=4)
    type: CourseType
    weekly_contact_slots: int = Field(ge=1)
    session_pattern: str = Field(min_length=1)
    is_elective: bool = False
    elective_group: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _infer_defaults(cls, data: Any) -> Any:
        """Fill ``weekly_contact_slots`` and ``session_pattern`` when omitted."""

        if not isinstance(data, dict):
            return data
        values = dict(data)

        course_type = str(values.get("type", "")).strip().lower()
        if course_type == "theory":
            course_type = "lecture"
        values["type"] = course_type

        credit_raw = values.get("credit_hours")
        try:
            credit = int(credit_raw)
        except (TypeError, ValueError):
            credit = None

        weekly_raw = values.get("weekly_contact_slots")
        if weekly_raw in (None, ""):
            weekly_raw = credit
        values["weekly_contact_slots"] = weekly_raw

        pattern_raw = values.get("session_pattern")
        if pattern_raw in (None, ""):
            if course_type == "lab":
                pattern_raw = str(weekly_raw)
            elif isinstance(weekly_raw, int) and weekly_raw > 0:
                pattern_raw = "+".join(["1"] * weekly_raw)
            else:
                pattern_raw = "1"
        values["session_pattern"] = str(pattern_raw).strip()
        return values

    @model_validator(mode="after")
    def _validate_pattern(self) -> "Course":
        lengths = self.session_lengths
        if not lengths:
            raise ValueError("session_pattern must contain at least one session")
        if any(length <= 0 for length in lengths):
            raise ValueError("session lengths must be positive")
        if sum(lengths) != self.weekly_contact_slots:
            raise ValueError(
                "session_pattern lengths must sum to weekly_contact_slots "
                f"({sum(lengths)} != {self.weekly_contact_slots})"
            )
        return self

    @property
    def session_lengths(self) -> list[int]:
        """Parsed session lengths, e.g. ``"1+1+1" -> [1, 1, 1]``."""

        parts = [part.strip() for part in self.session_pattern.split("+")]
        try:
            return [int(part) for part in parts if part]
        except ValueError as exc:
            raise ValueError(f"invalid session_pattern {self.session_pattern!r}") from exc


class Section(BaseModel):
    """A student batch that attends offerings."""

    model_config = _FROZEN

    section_id: str = Field(min_length=1)
    program: str = Field(min_length=1)
    semester: int = Field(ge=1, le=8)
    size: int = Field(gt=0)
    home_building: str = Field(default="Main", min_length=1)


class Teacher(BaseModel):
    """An anonymized faculty member."""

    model_config = _FROZEN

    teacher_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    rank: TeacherRank = "junior"
    employment: EmploymentType = "full_time"
    max_daily_slots: int = Field(default=4, gt=0)
    max_weekly_slots: int = Field(default=12, gt=0)


class TeacherAvailability(BaseModel):
    """One explicit availability row for a teacher and a day/period pair."""

    model_config = _FROZEN

    teacher_id: str = Field(min_length=1)
    day: str = Field(min_length=1)
    slot: int = Field(ge=0)
    status: AvailabilityStatus


class Room(BaseModel):
    """A lecture hall or laboratory."""

    model_config = _FROZEN

    room_id: str = Field(min_length=1)
    type: RoomType
    capacity: int = Field(gt=0)
    building: str = Field(default="Main", min_length=1)
    closed_slots: list[int] = Field(default_factory=list)

    @field_validator("closed_slots")
    @classmethod
    def _validate_closed_slots(cls, value: list[int]) -> list[int]:
        if any(slot < 0 for slot in value):
            raise ValueError("closed_slots cannot contain negative indices")
        return value


class Offering(BaseModel):
    """A weekly teaching commitment: one course taught to one or more sections."""

    model_config = _FROZEN

    offering_id: str = Field(min_length=1)
    course_id: str = Field(min_length=1)
    section_ids: list[str] = Field(min_length=1)
    teacher_id: str = Field(min_length=1)

    @field_validator("section_ids")
    @classmethod
    def _validate_section_ids(cls, value: list[str]) -> list[str]:
        if not value or any(not section_id for section_id in value):
            raise ValueError("section_ids must contain at least one non-empty id")
        return value


class StudentDemand(BaseModel):
    """An optional student-preference rule used by soft constraint S10."""

    model_config = _FROZEN

    demand_id: str = Field(min_length=1)
    section_id: str = Field(min_length=1)
    rule_type: DemandRule
    target_day: str | None = None
    weight: float = Field(default=1.0, ge=0.0)


class ValidationIssue(BaseModel):
    """A single loader/validator finding."""

    model_config = _FROZEN

    level: IssueLevel
    code: str
    file: str
    row: int | None = None
    field: str | None = None
    entity_id: str | None = None
    message: str
    suggested_fix: str = ""


class ValidationReport(BaseModel):
    """Aggregated validation output; counts are derived from ``issues``."""

    model_config = _FROZEN

    issues: list[ValidationIssue] = Field(default_factory=list)
    error_count: int = 0
    warn_count: int = 0
    info_count: int = 0
    is_valid: bool = True
    stats: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _derive_counts(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        values = dict(data)
        issues = values.get("issues") or []
        levels: list[str | None] = []
        for issue in issues:
            if isinstance(issue, ValidationIssue):
                levels.append(issue.level)
            elif isinstance(issue, dict):
                levels.append(issue.get("level"))
            else:
                levels.append(getattr(issue, "level", None))
        values["error_count"] = levels.count("ERROR")
        values["warn_count"] = levels.count("WARN")
        values["info_count"] = levels.count("INFO")
        values["is_valid"] = values["error_count"] == 0
        values.setdefault("stats", {})
        return values

    @classmethod
    def from_issues(
        cls,
        issues: list[ValidationIssue],
        stats: dict[str, Any] | None = None,
    ) -> "ValidationReport":
        """Build a report and let the model derive the counts."""

        return cls(issues=issues, stats=stats or {})


class Dataset(BaseModel):
    """The clean, immutable bundle consumed by Spec 2 (model/constraints)."""

    model_config = _FROZEN

    config: TimetableConfig
    courses: dict[str, Course]
    sections: dict[str, Section]
    teachers: dict[str, Teacher]
    availability: dict[tuple[str, int], AvailabilityStatus] = Field(default_factory=dict)
    rooms: dict[str, Room]
    offerings: list[Offering]
    student_demands: list[StudentDemand] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _materialize_availability(cls, data: Any) -> Any:
        """Make missing teacher/slot pairs explicit as ``available``.

        The CSV stays sparse (the exporter omits default rows), but consumers
        get a dense lookup table so ``dataset.availability[(tid, slot)]`` never
        raises for a valid teacher and slot.
        """

        if not isinstance(data, dict):
            return data
        values = dict(data)
        config = values.get("config")
        if isinstance(config, TimetableConfig):
            total_slots = config.total_slots
        elif isinstance(config, dict):
            try:
                total_slots = len(config.get("days", DEFAULT_DAYS)) * int(
                    config.get("slots_per_day", 6)
                )
            except (TypeError, ValueError):
                return values
        else:
            return values

        teachers = values.get("teachers") or {}
        if not teachers:
            return values

        availability = dict(values.get("availability") or {})
        for teacher_id in teachers:
            for slot in range(total_slots):
                availability.setdefault((teacher_id, slot), "available")
        values["availability"] = availability
        return values

    @model_validator(mode="after")
    def _validate_references(self) -> "Dataset":
        for course_id in self.courses:
            if not course_id:
                raise ValueError("course ids cannot be empty")
        for offering in self.offerings:
            if offering.course_id not in self.courses:
                raise ValueError(f"offering {offering.offering_id} references unknown course")
            if offering.teacher_id not in self.teachers:
                raise ValueError(f"offering {offering.offering_id} references unknown teacher")
            for section_id in offering.section_ids:
                if section_id not in self.sections:
                    raise ValueError(
                        f"offering {offering.offering_id} references unknown section {section_id}"
                    )
        for teacher_id, flat_slot in self.availability:
            if teacher_id not in self.teachers:
                raise ValueError(f"availability references unknown teacher {teacher_id}")
            if not 0 <= flat_slot < self.config.total_slots:
                raise ValueError(f"availability references out-of-range slot {flat_slot}")
        for demand in self.student_demands:
            if demand.section_id not in self.sections:
                raise ValueError(
                    f"student demand {demand.demand_id} references unknown section"
                )
        return self

    @property
    def total_weekly_slots(self) -> int:
        """Convenience mirror of ``config.total_slots``."""

        return self.config.total_slots

    def status_for(self, teacher_id: str, flat_slot: int) -> AvailabilityStatus:
        """Return the teacher's status, defaulting missing rows to ``available``."""

        return self.availability.get((teacher_id, flat_slot), "available")
