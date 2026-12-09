"""Dataset loading for the experiment worker.

Datasets are immutable after loading and cached per process; a fresh child
process per run means the cache cannot leak between experiment tasks.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from timetabler.data import Dataset, load_dataset
from timetabler.model import Problem, build_problem

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"


@lru_cache(maxsize=None)
def dataset(dataset_id: str) -> Dataset:
    """Load one named dataset or raise a diagnostic error."""

    path = DATA_ROOT / dataset_id
    loaded, report = load_dataset(path)
    if loaded is None:
        raise RuntimeError(
            f"dataset {dataset_id!r} did not load: {report.error_count} error(s), "
            f"{report.warn_count} warning(s)"
        )
    return loaded


def problem(dataset_id: str) -> Problem:
    """Build a fresh problem for a named dataset."""

    return build_problem(dataset(dataset_id))


def dataset_ids() -> tuple[str, ...]:
    return ("base", "scaled_50", "scaled_150")


__all__ = ["DATA_ROOT", "REPO_ROOT", "dataset", "dataset_ids", "problem"]
