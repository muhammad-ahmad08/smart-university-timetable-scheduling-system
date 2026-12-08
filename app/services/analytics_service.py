"""Analytics service: run history, fairness, utilisation and experiment tables.

Pure counting lives here so the Analytics page can stay declarative.  Any value
that is also a soft-cost term is computed with the same definition as
``evaluate``; the S1-gap equality is covered by a test.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import pandas as pd
import plotly.graph_objects as go

from timetabler.constraints import CostBreakdown, evaluate
from timetabler.experiments import RunRecord, fairness_summary, teacher_fairness
from timetabler.model import Problem, Solution

HISTORY_COLUMNS = ["step", "elapsed_s", "evaluations", "best_cost", "best_hv", "best_soft", "current_cost"]


def run_history_table(records: Sequence[RunRecord]) -> pd.DataFrame:
    """Shape registry records into the Analytics run-history table."""
    columns = [
        "run_id", "created_at", "algorithm", "dataset_id", "seed", "hard_violations",
        "soft_total", "runtime_s", "stop_reason", "source",
    ]
    rows = [
        {
            "run_id": record.run_id,
            "created_at": record.created_at,
            "algorithm": record.algorithm,
            "dataset_id": record.dataset_id,
            "seed": record.seed,
            "hard_violations": record.metrics.get("hard_violations"),
            "soft_total": record.metrics.get("soft_total"),
            "runtime_s": record.metrics.get("runtime_s"),
            "stop_reason": record.metrics.get("stop_reason"),
            "source": record.source,
        }
        for record in records
    ]
    return pd.DataFrame(rows, columns=columns)


def load_history(record: RunRecord, runs_dir: Path) -> pd.DataFrame:
    """Load one run's optional sampled history, returning an empty frame if absent."""
    if not record.history_file:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    path = Path(runs_dir) / record.history_file
    if not path.is_file():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    return pd.read_csv(path)


def overlay_figure(records: Sequence[RunRecord], runs_dir: Path, *, x: str = "evaluations") -> go.Figure:
    """Build a convergence comparison figure from selected run histories."""
    figure = go.Figure()
    for record in records:
        frame = load_history(record, runs_dir)
        if frame.empty or x not in frame or "best_cost" not in frame:
            continue
        figure.add_trace(
            go.Scatter(
                x=frame[x],
                y=frame["best_cost"],
                mode="lines",
                name=f"{record.algorithm} s{record.seed} ({record.run_id[-6:]})",
            )
        )
    figure.update_layout(xaxis_title=x, yaxis_title="best cost", legend_title="run")
    return figure


def term_comparison(records: Sequence[RunRecord]) -> pd.DataFrame:
    """Return one row per run with its S1–S11 weighted breakdown."""
    rows = []
    for record in records:
        weighted = record.metrics.get("soft_weighted", {})
        row = {"run_id": record.run_id, "algorithm": record.algorithm}
        row.update({term: weighted.get(term, 0.0) for term in (f"S{i}" for i in range(1, 12))})
        rows.append(row)
    return pd.DataFrame(rows)


def fairness_tables(problem: Problem, solution: Solution, breakdown: CostBreakdown | None = None):
    """Return teacher-attributed penalties and the corresponding fairness summary."""
    frame = teacher_fairness(problem, solution, breakdown)
    return frame, fairness_summary(frame)


def utilisation_tables(problem: Problem, solution: Solution) -> dict[str, pd.DataFrame]:
    """Compute room use, teacher demand and per-section daily gap tables."""
    config = problem.config
    periods = config.slots_per_day
    rooms: dict[str, dict] = {}
    for room_id in problem.room_ids:
        room = problem.dataset.rooms[room_id]
        available = max(0, config.total_slots - len(set(room.closed_slots)))
        rooms[room_id] = {
            "room_id": room_id,
            "type": room.type,
            "building": room.building,
            "capacity": room.capacity,
            "occupied_slots": 0,
            "available_slots": available,
        }
    for idx, event in enumerate(problem.events):
        start, room_idx = solution.placements[idx]
        rooms[problem.room_ids[room_idx]]["occupied_slots"] += event.duration
    room_frame = pd.DataFrame(list(rooms.values()))
    room_frame["utilisation"] = room_frame.apply(
        lambda row: (row["occupied_slots"] / row["available_slots"]) if row["available_slots"] else 0.0,
        axis=1,
    )

    teacher_rows = []
    for teacher_id in problem.teacher_ids:
        load = sum(event.duration for idx, event in enumerate(problem.events) if event.teacher_id == teacher_id)
        teacher_rows.append(
            {
                "teacher_id": teacher_id,
                "name": problem.dataset.teachers[teacher_id].name,
                "load_slots": load,
                "max_weekly": problem.dataset.teachers[teacher_id].max_weekly_slots,
                "over_limit": load > problem.dataset.teachers[teacher_id].max_weekly_slots,
            }
        )
    teacher_frame = pd.DataFrame(teacher_rows)

    gap_rows = []
    for section_id in problem.section_ids:
        for day_idx, day in enumerate(config.days):
            occupied = set()
            for idx, event in enumerate(problem.events):
                if section_id not in event.section_ids:
                    continue
                start, _room = solution.placements[idx]
                for slot in range(start, start + event.duration):
                    if slot // periods == day_idx:
                        occupied.add(slot % periods)
            gap = max(occupied) - min(occupied) + 1 - len(occupied) if len(occupied) > 1 else 0
            gap_rows.append({"section_id": section_id, "day": day, "idle_gaps": gap})
    gap_frame = pd.DataFrame(gap_rows)
    return {"rooms": room_frame, "teachers": teacher_frame, "section_gaps": gap_frame}


def section_gap_total(problem: Problem, solution: Solution) -> int:
    """Sum section-day idle gaps using the S1 occupancy definition."""
    return int(utilisation_tables(problem, solution)["section_gaps"]["idle_gaps"].sum())


def load_results_csv(path: Path) -> pd.DataFrame:
    """Load Spec 7 results when present; missing or malformed files are empty state."""
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return pd.DataFrame()


__all__ = [
    "fairness_tables",
    "load_history",
    "load_results_csv",
    "overlay_figure",
    "run_history_table",
    "section_gap_total",
    "term_comparison",
    "utilisation_tables",
]
