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
from .results import load_results
from .style import ALGORITHM_COLORS, ALGORITHM_LINESTYLES, ALGORITHM_MARKERS, PALETTE
from .suites import SEEDS, RunSpec


def run_suite(*args, **kwargs):
    """Lazy wrapper so importing the GUI-side package stays lightweight."""

    from .runner import run_suite as _run_suite

    return _run_suite(*args, **kwargs)


def analyze(*args, **kwargs):
    """Lazy wrapper for the table/figure pipeline."""

    from .analysis.pipeline import analyze_results

    return analyze_results(*args, **kwargs)


__all__ = [
    "ALGORITHM_COLORS",
    "ALGORITHM_LINESTYLES",
    "ALGORITHM_MARKERS",
    "PALETTE",
    "RunRecord",
    "RunSpec",
    "SEEDS",
    "analyze",
    "dataset_fingerprint",
    "fairness_summary",
    "gini",
    "list_runs",
    "load_results",
    "load_run",
    "problem_dataset",
    "run_suite",
    "save_dataset_snapshot",
    "save_repair_run",
    "save_run",
    "teacher_fairness",
]
