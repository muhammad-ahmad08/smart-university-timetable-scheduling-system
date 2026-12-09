"""Pure Spec 7 analysis helpers (no solver or GUI imports)."""

from .curves import aggregate, align, best_known_soft, pareto_front, time_to_5pct
from .diagnosis import classify, diagnose_event, diagnose_events, event_features
from .stats import (
    bootstrap_ci,
    cliffs_delta,
    delta_magnitude,
    holm,
    mann_whitney,
    summarize,
    wilcoxon_signed,
)

__all__ = [
    "aggregate",
    "align",
    "best_known_soft",
    "bootstrap_ci",
    "classify",
    "cliffs_delta",
    "delta_magnitude",
    "diagnose_event",
    "diagnose_events",
    "event_features",
    "holm",
    "mann_whitney",
    "pareto_front",
    "summarize",
    "time_to_5pct",
    "wilcoxon_signed",
]
