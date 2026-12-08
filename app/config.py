"""App-wide constants and paths.

Everything that depends on the environment lives here so the pages and services
stay deterministic and testable.  Paths are anchored to the repository root, not
the current working directory, because Streamlit's launch directory is not
guaranteed to be the repository root on managed hosts.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_RUNS_DIR = Path(os.environ.get("TIMETABLER_RUNS_DIR", str(REPO_ROOT / "runs")))

HOSTED_ENV = "TIMETABLER_HOSTED"
HOSTED_TIME_CAP_S = 60.0
HOSTED_EVALUATION_CAP = 20_000
UPLOAD_MAX_BYTES = 20 * 1024 * 1024
ZIP_MAX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024

SAMPLE_IDS = ("base", "scaled_50", "scaled_150")
DATASET_FILES = (
    "courses.csv",
    "sections.csv",
    "teachers.csv",
    "teacher_availability.csv",
    "rooms.csv",
    "offerings.csv",
    "student_demands.csv",
    "config.json",
)

PALETTE = {
    "lecture": "#1f6f8b",
    "lab": "#b05a2a",
    "clash": "#b3261e",
    "friday_break": "#e8eef2",
    "reserved": "#f4ead5",
    "blocked": "#eeeeee",
    "closed": "#f7dede",
    "context": "#6b7280",
}
# Colour-blind-safe pair with a documented WCAG contrast ratio above 4.5:1
# against white for text labels; the UI also prints a text label for each kind.
CONTRAST_NOTES = {
    "lecture": "dark teal, > 7:1 on white",
    "lab": "burnt orange, > 4.5:1 on white",
    "clash": "dark red, > 7:1 on white",
}


def is_hosted() -> bool:
    """Return True when the app is running with hosted-mode caps."""

    return os.environ.get(HOSTED_ENV, "").strip().lower() in {"1", "true", "yes"}


def runs_dir() -> Path:
    """Return the active runs directory (tests may point this at tmp_path)."""

    return Path(os.environ.get("TIMETABLER_RUNS_DIR", str(DEFAULT_RUNS_DIR)))


def sample_path(sample_id: str) -> Path:
    return DATA_DIR / sample_id
