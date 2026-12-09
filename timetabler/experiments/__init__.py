"""Experiment infrastructure shared by the GUI and Spec 7.

The registry and fairness helpers are created here because the GUI needs them
first; Spec 7 extends them without changing their frozen signatures.
"""

from .fairness import fairness_summary, gini, teacher_fairness
from .registry import (
    RunRecord,
    dataset_fingerprint,
    list_runs,
    load_run,
    problem_dataset,
    save_dataset_snapshot,
    save_repair_run,
    save_run,
)
from .style import ALGORITHM_COLORS, ALGORITHM_LINESTYLES, ALGORITHM_MARKERS, PALETTE

__all__ = [
    "ALGORITHM_COLORS",
    "ALGORITHM_LINESTYLES",
    "ALGORITHM_MARKERS",
    "PALETTE",
    "RunRecord",
    "dataset_fingerprint",
    "fairness_summary",
    "gini",
    "list_runs",
    "load_run",
    "problem_dataset",
    "save_dataset_snapshot",
    "save_repair_run",
    "save_run",
    "teacher_fairness",
]
