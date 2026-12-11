"""Statistical tests for Spec 7.

This is the only module allowed to import scipy.  The wrapper functions keep
the analysis code readable and make the statistical choices (two-sided tests,
paired signed-rank, seeded bootstrap) explicit and testable.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats as scipy_stats


def summarize(x: Sequence[float]) -> dict[str, float | int]:
    """Return n, mean, sample SD, median, quartiles, min and max."""

    values = np.asarray(list(x), dtype=np.float64)
    if values.size == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "sd": 0.0,
            "median": 0.0,
            "q1": 0.0,
            "q3": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Return Cliff's delta (#a>b - #a<b) / (n_a * n_b)."""

    left = np.asarray(list(a), dtype=np.float64)
    right = np.asarray(list(b), dtype=np.float64)
    if left.size == 0 or right.size == 0:
        return 0.0
    greater = float(np.sum(left[:, None] > right[None, :]))
    lesser = float(np.sum(left[:, None] < right[None, :]))
    return (greater - lesser) / (left.size * right.size)


def delta_magnitude(delta: float) -> str:
    """Label an effect size using the documented thresholds."""

    magnitude = abs(float(delta))
    if magnitude < 0.147:
        return "negligible"
    if magnitude < 0.33:
        return "small"
    if magnitude < 0.474:
        return "medium"
    return "large"


def mann_whitney(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sided Mann-Whitney U with Cliff's delta effect size."""

    left = np.asarray(list(a), dtype=np.float64)
    right = np.asarray(list(b), dtype=np.float64)
    if left.size == 0 or right.size == 0:
        return {
            "U": 0.0,
            "p": 1.0,
            "n_a": int(left.size),
            "n_b": int(right.size),
            "cliffs_delta": 0.0,
            "magnitude": "negligible",
            "method": "not_applicable",
        }
    combined = np.concatenate([left, right])
    has_ties = np.unique(combined).size < combined.size
    method = "exact" if min(left.size, right.size) <= 8 and not has_ties else "asymptotic"
    if np.ptp(combined) == 0.0:
        return {
            "U": float(left.size * right.size) / 2.0,
            "p": 1.0,
            "n_a": int(left.size),
            "n_b": int(right.size),
            "cliffs_delta": 0.0,
            "magnitude": "negligible",
            "method": method,
        }
    result = scipy_stats.mannwhitneyu(left, right, alternative="two-sided", method="auto")
    delta = cliffs_delta(left, right)
    return {
        "U": float(result.statistic),
        "p": float(result.pvalue),
        "n_a": int(left.size),
        "n_b": int(right.size),
        "cliffs_delta": delta,
        "magnitude": delta_magnitude(delta),
        "method": method,
    }


def bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    stat: str = "median_diff",
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Return a seeded percentile bootstrap CI for ``b - a``.

    ``median_diff`` and ``mean_diff`` are supported.  The difference is always
    computed as the second sample minus the first, so callers can report
    "SA - GA" consistently.
    """

    left = np.asarray(list(a), dtype=np.float64)
    right = np.asarray(list(b), dtype=np.float64)
    if left.size == 0 or right.size == 0:
        return (0.0, 0.0)
    if stat not in {"median_diff", "mean_diff"}:
        raise ValueError("stat must be 'median_diff' or 'mean_diff'")
    reducer = np.median if stat == "median_diff" else np.mean
    rng = np.random.default_rng(seed)
    left_idx = rng.integers(0, left.size, size=(n_boot, left.size))
    right_idx = rng.integers(0, right.size, size=(n_boot, right.size))
    differences = reducer(right[right_idx], axis=1) - reducer(left[left_idx], axis=1)
    lower = float(np.quantile(differences, alpha / 2.0))
    upper = float(np.quantile(differences, 1.0 - alpha / 2.0))
    return (lower, upper)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in the input order."""

    p_values = np.asarray(list(pvalues), dtype=np.float64)
    count = p_values.size
    if count == 0:
        return []
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty(count, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, float(p_values[index]) * (count - rank))
        running = max(running, value)
        adjusted[index] = running
    return [float(value) for value in adjusted]


def wilcoxon_signed(a: Sequence[float], b: Sequence[float]) -> dict:
    """Paired signed-rank test on ``b - a`` with zero differences removed."""

    left = np.asarray(list(a), dtype=np.float64)
    right = np.asarray(list(b), dtype=np.float64)
    if left.size != right.size:
        raise ValueError("wilcoxon_signed needs equally sized paired samples")
    differences = right - left
    nonzero = differences[differences != 0]
    n_eff = int(nonzero.size)
    if n_eff == 0:
        return {"statistic": 0.0, "p": 1.0, "n_eff": 0}
    result = scipy_stats.wilcoxon(left, right, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(result.statistic), "p": float(result.pvalue), "n_eff": n_eff}


__all__ = [
    "bootstrap_ci",
    "cliffs_delta",
    "delta_magnitude",
    "holm",
    "mann_whitney",
    "summarize",
    "wilcoxon_signed",
]
