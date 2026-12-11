"""Pure Spec 7 analysis helpers (no solver or GUI imports)."""

from .curves import (
    BEST_KNOWN_GROUP_KEYS,
    aggregate,
    align,
    best_known_soft,
    median_ga_soft,
    pareto_front,
    result_group_key,
    time_to_5pct,
    time_to_soft_threshold,
    time_to_thresholds,
    time_to_within_percent,
)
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
    "BEST_KNOWN_GROUP_KEYS",
    "bootstrap_ci",
    "classify",
    "cliffs_delta",
    "delta_magnitude",
    "diagnose_event",
    "diagnose_events",
    "event_features",
    "holm",
    "mann_whitney",
    "median_ga_soft",
    "pareto_front",
    "result_group_key",
    "summarize",
    "time_to_5pct",
    "time_to_soft_threshold",
    "time_to_thresholds",
    "time_to_within_percent",
    "wilcoxon_signed",
]
