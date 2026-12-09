"""Shared visual style for the GUI and the Spec 7 report assets.

Keeping the palette in one dependency-light module prevents the Streamlit app
and the generated figures from drifting apart.  The GA/SA pair is the
colour-blind-safe Okabe-Ito blue/vermillion pair; figures also use different
markers and line styles so they survive greyscale printing.
"""

from __future__ import annotations

from typing import Any

# Existing GUI palette; the same keys are re-exported by ``app.config``.
PALETTE: dict[str, str] = {
    "lecture": "#1f6f8b",
    "lab": "#b05a2a",
    "clash": "#b3261e",
    "friday_break": "#e8eef2",
    "reserved": "#f4ead5",
    "blocked": "#eeeeee",
    "closed": "#f7dede",
    "context": "#6b7280",
}

# Single source of truth for algorithm identity across every figure and the GUI.
ALGORITHM_COLORS: dict[str, str] = {
    "ga": "#0072B2",
    "sa": "#D55E00",
}

ALGORITHM_MARKERS: dict[str, str] = {
    "ga": "o",
    "sa": "s",
}

ALGORITHM_LINESTYLES: dict[str, str] = {
    "ga": "-",
    "sa": "--",
}

FIGURE_DPI = 300
CAPTION_FONT_SIZE = 8


def rc_params() -> dict[str, Any]:
    """Return matplotlib rcParams shared by every report figure."""

    return {
        "figure.dpi": 100,
        "savefig.dpi": FIGURE_DPI,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }


def caption(
    *,
    experiment: str,
    dataset: str,
    seeds: str,
    budget: str,
    n: int,
    commit: str,
    extra: str = "",
) -> str:
    """Build the standard table/figure caption required by the spec."""

    text = (
        f"{experiment}; dataset: {dataset}; seeds: {seeds}; budget: {budget}; "
        f"n={n}; solver commit: {commit}"
    )
    return f"{text}; {extra}" if extra else text


__all__ = [
    "ALGORITHM_COLORS",
    "ALGORITHM_LINESTYLES",
    "ALGORITHM_MARKERS",
    "CAPTION_FONT_SIZE",
    "FIGURE_DPI",
    "PALETTE",
    "caption",
    "rc_params",
]
