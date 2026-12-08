"""Spec 5 dynamic re-scheduling engine.

GUI-free: Spec 6 only displays the disruptions, results, diffs and versions
produced here.  Repair uses the same Problem, evaluator, moves and verifier as
GA and SA; it only adds the perturbation penalty and locking logic.
"""

from .disruption import (
    Disruption,
    DisruptionPreview,
    apply_disruption,
    precheck,
    preview_disruption,
    room_closed,
    teacher_unavailable,
)
from .perturbation import (
    RepairPenalty,
    event_delta,
    related_neighbourhood,
    unlock_neighbourhood,
)
from .repair import (
    DEFAULT_PARAMS,
    RepairResult,
    UnplaceableEvent,
    full_resolve,
    repair,
    resolve_repair_params,
)
from .scenarios import random_disruption
from .versions import (
    DIFF_COLUMNS,
    EventChange,
    TimetableVersion,
    VersionStore,
    diff_rows,
    diff_solutions,
    diff_to_csv,
)

__all__ = [
    "DEFAULT_PARAMS",
    "DIFF_COLUMNS",
    "Disruption",
    "DisruptionPreview",
    "EventChange",
    "RepairPenalty",
    "RepairResult",
    "TimetableVersion",
    "UnplaceableEvent",
    "VersionStore",
    "apply_disruption",
    "diff_rows",
    "diff_solutions",
    "diff_to_csv",
    "event_delta",
    "full_resolve",
    "precheck",
    "preview_disruption",
    "random_disruption",
    "related_neighbourhood",
    "repair",
    "resolve_repair_params",
    "room_closed",
    "teacher_unavailable",
    "unlock_neighbourhood",
]
