"""Public data-layer API for Spec 1.

``generate_base_dataset`` and ``scale_dataset`` are imported lazily so that
``python -m timetabler.data.generator`` can execute without importing its own
module twice (which would otherwise emit a runpy warning).
"""

from __future__ import annotations

import importlib
from typing import Any

from .exporter import (
    dataset_summary,
    export_dataset,
    render_data_description,
    write_data_description,
)
from .loader import load_dataset, validate_dataset
from .schemas import (
    AvailabilityStatus,
    Course,
    Dataset,
    DemandRule,
    EmploymentType,
    Offering,
    Room,
    Section,
    StudentDemand,
    Teacher,
    TeacherAvailability,
    TimetableConfig,
    ValidationIssue,
    ValidationReport,
)

__all__ = [
    "AvailabilityStatus",
    "Course",
    "Dataset",
    "DemandRule",
    "EmploymentType",
    "Offering",
    "Room",
    "Section",
    "StudentDemand",
    "Teacher",
    "TeacherAvailability",
    "TimetableConfig",
    "ValidationIssue",
    "ValidationReport",
    "dataset_summary",
    "export_dataset",
    "generate_base_dataset",
    "load_dataset",
    "render_data_description",
    "scale_dataset",
    "validate_dataset",
    "write_data_description",
]

_LAZY_EXPORTS = {"generate_base_dataset", "scale_dataset"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        generator = importlib.import_module(".generator", __name__)
        return getattr(generator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
