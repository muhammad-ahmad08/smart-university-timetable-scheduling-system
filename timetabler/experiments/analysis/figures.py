"""Build report figures F1-F9 (PNG at 300 dpi plus Plotly JSON)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.tools

from timetabler.experiments.analysis.curves import aggregate, align, pareto_front
from timetabler.experiments.analysis.stats import holm, mann_whitney
from timetabler.experiments.style import (
    ALGORITHM_COLORS,
    ALGORITHM_LINESTYLES,
    ALGORITHM_MARKERS,
    FIGURE_DPI,
    caption,
    rc_params,
)


def _apply_style() -> None:
    plt.rcParams.update(rc_params())


def _empty(title: str, message: str):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    return fig


def _algorithm_plot(ax, algorithm: str, **kwargs) -> None:
    ax_kwargs = {
        "color": ALGORITHM_COLORS[algorithm],
        "linestyle": ALGORITHM_LINESTYLES[algorithm],
        "marker": ALGORITHM_MARKERS[algorithm],
        "label": algorithm.upper(),
    }
    ax_kwargs.update(kwargs)
    ax.plot(**ax_kwargs)


def figure_f1(histories: dict[str, list[list[dict[str, Any]]]] | None = None):
    """Convergence: median with min-max band for GA and SA."""

    _apply_style()
    if not histories or not any(histories.values()):
        return _empty("F1 Convergence", "No histories available")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, x_name in zip(axes, ("evaluations", "elapsed_s")):
        for algorithm in ("ga", "sa"):
            runs = histories.get(algorithm, [])
            if not runs:
                continue
            max_x = max(float(row.get(x_name, 0.0)) for rows in runs for row in rows)
            grid = np.linspace(0.0, max_x, 80)
            values = aggregate(align(runs, x_name, grid, value="best_soft"))
            axis.plot(
                grid,
                values["median"],
                color=ALGORITHM_COLORS[algorithm],
                linestyle=ALGORITHM_LINESTYLES[algorithm],
                label=f"{algorithm.upper()} median",
            )
            axis.fill_between(
                grid,
                values["min"],
                values["max"],
                color=ALGORITHM_COLORS[algorithm],
                alpha=0.15,
            )
        axis.set_xlabel(x_name.replace("_", " "))
        axis.set_ylabel("best soft cost")
        axis.set_title(f"F1 convergence by {x_name.replace('_', ' ')}")
        axis.legend()
    fig.tight_layout()
    return fig


def figure_f2(results: pd.DataFrame):
    _apply_style()
    e1 = results[results["experiment"] == "e1"] if not results.empty else results
    if e1 is None or e1.empty:
        return _empty("F2 Runtime", "No E1 runs available")
    groups = [
        (algorithm, mode, group)
        for (algorithm, mode), group in e1.groupby(["algorithm", "budget_mode"], sort=True)
    ]
    labels = [f"{algorithm.upper()}-{mode}" for algorithm, mode, _ in groups]
    milestones = (
        ("5%", "time_to_5pct_s", "evals_to_5pct"),
        ("10%", "time_to_10pct_s", "evals_to_10pct"),
        ("25%", "time_to_25pct_s", "evals_to_25pct"),
        ("50%", "time_to_50pct_s", "evals_to_50pct"),
        ("GA median", "time_to_ga_median_s", "evals_to_ga_median"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.9, len(milestones)))
    positions = np.arange(len(groups), dtype=float)
    width = 0.8 / len(milestones)
    for axis, value_index, ylabel, title in (
        (axes[0], 1, "median seconds to threshold", "F2 time to soft-cost thresholds"),
        (axes[1], 2, "median evaluations to threshold", "F2 evaluations to soft-cost thresholds"),
    ):
        for milestone_index, (label, time_column, eval_column) in enumerate(milestones):
            column = time_column if value_index == 1 else eval_column
            heights = [float(group[column].median()) for _, _, group in groups]
            offset = (milestone_index - (len(milestones) - 1) / 2) * width
            axis.bar(positions + offset, heights, width=width, color=colors[milestone_index], label=label)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=25, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.legend(title="Threshold", fontsize=8)
    fig.tight_layout()
    return fig


def figure_f3(results: pd.DataFrame, manifest_payload: dict[str, Any] | None = None):
    _apply_style()
    e4 = results[results["experiment"] == "e4"].copy() if not results.empty else results
    e1_base = results[
        (results["experiment"] == "e1")
        & (results["budget_mode"] == "evals")
        & (pd.to_numeric(results["max_evaluations"], errors="coerce") == 30000)
    ].copy() if not results.empty else results
    if not e1_base.empty:
        e1_base["dataset_id"] = "base"
        e1_base["scale"] = 1.0
        e4 = pd.concat([e4, e1_base], ignore_index=True)
    if e4 is None or e4.empty:
        return _empty("F3 Scalability", "No E4 runs available")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    event_counts = {
        key: value.get("events")
        for key, value in ((manifest_payload or {}).get("datasets") or {}).items()
    }
    plotted = (
        e4.groupby(["dataset_id", "algorithm"], sort=True)
        .agg(runtime_s=("runtime_s", "mean"), total_cost=("total_cost", "mean"))
        .reset_index()
    )
    for algorithm, group in plotted.groupby("algorithm", sort=True):
        events = group["dataset_id"].map(event_counts)
        axes[0].scatter(
            events,
            group["runtime_s"],
            color=ALGORITHM_COLORS[algorithm],
            marker=ALGORITHM_MARKERS[algorithm],
            label=algorithm.upper(),
        )
        axes[1].scatter(
            events,
            group["total_cost"],
            color=ALGORITHM_COLORS[algorithm],
            marker=ALGORITHM_MARKERS[algorithm],
            label=algorithm.upper(),
        )
    axes[0].set_xlabel("number of events")
    axes[0].set_ylabel("runtime (s)")
    axes[0].set_title("F3 runtime vs scale")
    axes[1].set_xlabel("number of events")
    axes[1].set_ylabel("final cost")
    axes[1].set_title("F3 cost vs scale")
    axes[0].legend()
    fig.tight_layout()
    return fig


def figure_f4(results: pd.DataFrame):
    _apply_style()
    e5 = results[results["experiment"] == "e5"] if not results.empty else results
    if e5 is None or e5.empty:
        return _empty("F4 Sensitivity", "No E5 runs available")
    factors = [factor for factor in sorted(e5["factor"].unique()) if factor != "default"]
    fig, axes = plt.subplots(1, max(1, len(factors)), figsize=(3.2 * max(1, len(factors)), 3.6), squeeze=False)
    for axis, factor in zip(axes[0], factors):
        frame = e5[e5["factor"] == factor]
        levels = sorted(frame["level"].unique())
        data = [frame[frame["level"] == level]["total_cost"].astype(float).tolist() for level in levels]
        axis.boxplot(data, tick_labels=levels)
        axis.set_title(f"F4 {factor}")
        axis.set_ylabel("final cost")
        axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def figure_f5(results: pd.DataFrame):
    _apply_style()
    e1 = results[results["experiment"] == "e1"] if not results.empty else results
    if e1 is None or e1.empty:
        return _empty("F5 Robustness", "No E1 runs available")
    modes = sorted(e1["budget_mode"].unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(5 * len(modes), 3.8), squeeze=False)
    pvalues: list[float] = []
    results: list[dict[str, float]] = []
    for mode in modes:
        frame = e1[e1["budget_mode"] == mode]
        ga = frame[frame["algorithm"] == "ga"]["total_cost"].astype(float).tolist()
        sa = frame[frame["algorithm"] == "sa"]["total_cost"].astype(float).tolist()
        test = mann_whitney(ga, sa)
        pvalues.append(test["p"])
        results.append(test)
    adjusted = holm(pvalues)
    for axis, mode, test, p_holm in zip(axes[0], modes, results, adjusted):
        frame = e1[e1["budget_mode"] == mode]
        data = [
            frame[frame["algorithm"] == algorithm]["total_cost"].astype(float).tolist()
            for algorithm in ("ga", "sa")
        ]
        boxes = axis.boxplot(data, tick_labels=["GA", "SA"], patch_artist=True)
        for patch, algorithm in zip(boxes["boxes"], ("ga", "sa")):
            patch.set_facecolor(ALGORITHM_COLORS[algorithm])
            patch.set_alpha(0.55)
        axis.set_title(f"F5 {mode} budget")
        axis.set_ylabel("total cost")
        axis.text(
            0.02,
            0.98,
            f"Holm p={p_holm:.3g}\nCliff's d={test['cliffs_delta']:.2f} ({test['magnitude']})",
            transform=axis.transAxes,
            va="top",
            fontsize=8,
        )
    fig.tight_layout()
    return fig


def figure_f6(results: pd.DataFrame, diagnosis: pd.DataFrame | None = None):
    _apply_style()
    stress = results[results["stress"] == True] if not results.empty else results  # noqa: E712
    if stress is None or stress.empty:
        return _empty("F6 Error analysis", "No stress runs available")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    constraints = ["h1", "h2", "h4", "h10"]
    bottom = np.zeros(len(stress))
    labels = [f"{row.algorithm}-{row.seed}" for row in stress.itertuples()]
    for constraint in constraints:
        values = stress[constraint].astype(float).to_numpy()
        axes[0].bar(labels, values, bottom=bottom, label=constraint.upper())
        bottom += values
    axes[0].set_title("F6 hard violations by type")
    axes[0].tick_params(axis="x", rotation=60, labelsize=6)
    axes[0].legend()
    if diagnosis is not None and not diagnosis.empty:
        counts = diagnosis["category"].value_counts().sort_index()
        axes[1].bar(counts.index, counts.values, color=ALGORITHM_COLORS["sa"])
        axes[1].tick_params(axis="x", rotation=25)
    else:
        axes[1].text(0.5, 0.5, "No diagnosis data", ha="center", va="center", transform=axes[1].transAxes)
    axes[1].set_title("F6 diagnosis categories")
    fig.tight_layout()
    return fig


def figure_f7(results: pd.DataFrame):
    _apply_style()
    e8 = results[results["experiment"] == "e8"] if not results.empty else results
    if e8 is None or e8.empty:
        return _empty("F7 Trade-off", "No E8 runs available")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    points = list(zip(e8["student_score"].astype(float), e8["teacher_score"].astype(float)))
    axes[0].scatter(
        e8["student_score"],
        e8["teacher_score"],
        color=ALGORITHM_COLORS["sa"],
        marker=ALGORITHM_MARKERS["sa"],
        label="SA weight configs",
    )
    front = pareto_front(points, minimize=(True, True))
    if front:
        ordered = sorted((points[index] for index in front), key=lambda pair: pair[0])
        axes[0].plot(
            [point[0] for point in ordered],
            [point[1] for point in ordered],
            color=ALGORITHM_COLORS["ga"],
            linestyle=ALGORITHM_LINESTYLES["ga"],
            marker=ALGORITHM_MARKERS["ga"],
            label="Pareto front",
        )
    axes[0].set_xlabel("student score (normalised)")
    axes[0].set_ylabel("teacher score (normalised)")
    axes[0].set_title("F7 student vs teacher trade-off")
    axes[0].legend()
    axes[1].scatter(
        e8["s1"],
        e8["s6"],
        color=ALGORITHM_COLORS["sa"],
        marker=ALGORITHM_MARKERS["sa"],
    )
    axes[1].set_xlabel("S1 mean (normalised)")
    axes[1].set_ylabel("S6 mean (normalised)")
    axes[1].set_title("F7 S1 vs S6")
    fig.tight_layout()
    return fig


def figure_f8(repair: pd.DataFrame):
    _apply_style()
    if repair is None or repair.empty:
        return _empty("F8 Repair", "No E9 repair data available")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    strategies = sorted(repair["strategy"].unique())
    successful = repair[repair["status"] != "impossible"]
    data = [successful[successful["strategy"] == strategy]["moved_count"].dropna().astype(float).tolist() for strategy in strategies]
    if any(data):
        axes[0].boxplot(data, tick_labels=strategies)
    else:
        axes[0].text(0.5, 0.5, "No successful outcomes", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_xticks(range(1, len(strategies) + 1), strategies)
    axes[0].set_ylabel("moved events")
    axes[0].set_title("F8 moves per strategy (impossible excluded)")
    axes[0].tick_params(axis="x", rotation=25)
    runtimes = [float(repair[repair["strategy"] == strategy]["runtime_s"].median()) for strategy in strategies]
    axes[1].bar(strategies, runtimes, color=ALGORITHM_COLORS["sa"])
    axes[1].set_ylabel("median runtime (s)")
    axes[1].set_title("F8 runtime per strategy")
    axes[1].tick_params(axis="x", rotation=25)
    impossible = repair[repair["status"] == "impossible"]
    reasons = sorted(
        {
            str(reason)
            for reason in impossible.get("impossible_reason", pd.Series(dtype=str)).tolist()
            if str(reason).strip()
        }
    )
    count = int(impossible["scenario"].nunique())
    reason_text = "; ".join(reasons) if reasons else "none recorded"
    fig.suptitle(f"Impossible scenarios: {count}; reasons: {reason_text}", fontsize=8)
    fig.tight_layout()
    return fig


def figure_f9(fairness: pd.DataFrame | None):
    _apply_style()
    if fairness is None or fairness.empty:
        return _empty("F9 Fairness", "No fairness data available")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    groups = sorted(fairness["group"].astype(str).unique())
    data = [
        fairness[fairness["group"].astype(str) == group]["mean_penalty"].astype(float).tolist()
        for group in groups
    ]
    ax.boxplot(data, tick_labels=groups)
    ax.set_ylabel("mean per-teacher penalty")
    ax.set_title("F9 fairness by group")
    ax.tick_params(axis="x", rotation=25)
    return fig


def write_figure(fig, name: str, out_dir: Path, *, caption_text: str) -> None:
    """Save a figure as a 300 dpi PNG and a Plotly JSON, then append caption."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    try:
        plotly_figure = plotly.tools.mpl_to_plotly(fig)
        (out_dir / f"{name}.json").write_text(plotly_figure.to_json(), encoding="utf-8")
    finally:
        plt.close(fig)
    captions = out_dir.parent / "captions.md"
    with captions.open("a", encoding="utf-8") as handle:
        handle.write(f"**{name}**: {caption_text}\n\n")


def build_all_figures(
    results: pd.DataFrame,
    repair: pd.DataFrame,
    *,
    histories: dict[str, list[list[dict[str, Any]]]] | None = None,
    fairness: pd.DataFrame | None = None,
    diagnosis: pd.DataFrame | None = None,
    manifest_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "F1": figure_f1(histories),
        "F2": figure_f2(results),
        "F3": figure_f3(results, manifest_payload),
        "F4": figure_f4(results),
        "F5": figure_f5(results),
        "F6": figure_f6(results, diagnosis),
        "F7": figure_f7(results),
        "F8": figure_f8(repair),
        "F9": figure_f9(fairness),
    }


__all__ = [
    "build_all_figures",
    "figure_f1",
    "figure_f2",
    "figure_f3",
    "figure_f4",
    "figure_f5",
    "figure_f6",
    "figure_f7",
    "figure_f8",
    "figure_f9",
    "write_figure",
]
