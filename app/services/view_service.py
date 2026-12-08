"""View/export service: pure grid model, safe HTML and file exports.

The grid is built once and rendered by one escaped HTML function.  Exports use
the same model, so a CSV/PNG/PDF can never disagree with what the page shows.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from timetabler.constraints import explain_event
from timetabler.model import Problem, Solution, VerificationReport

from app.config import PALETTE

_EXPLANATION_CACHE: OrderedDict[tuple[int, tuple[tuple[int, int], ...], int], tuple] = OrderedDict()
_EXPLANATION_CACHE_LIMIT = 2048


def _cached_explain_event(problem: Problem, solution: Solution, event_idx: int):
    """Cache event notes by problem identity and immutable placement signature."""

    key = (id(problem), tuple(solution.placements), event_idx)
    notes = _EXPLANATION_CACHE.get(key)
    if notes is not None:
        _EXPLANATION_CACHE.move_to_end(key)
        return notes
    notes = tuple(explain_event(problem, solution, event_idx))
    _EXPLANATION_CACHE[key] = notes
    if len(_EXPLANATION_CACHE) > _EXPLANATION_CACHE_LIMIT:
        _EXPLANATION_CACHE.popitem(last=False)
    return notes

CSV_COLUMNS = (
    "event_id",
    "offering_id",
    "course_id",
    "course_title",
    "sections",
    "teacher_id",
    "teacher_name",
    "room_id",
    "day",
    "start_period",
    "start_label",
    "duration",
    "course_type",
)


@dataclass(frozen=True)
class CellEntry:
    event_id: str
    course_id: str
    title: str
    teacher: str
    room: str
    sections: tuple[str, ...]
    kind: Literal["lecture", "lab"]
    span: int
    is_continuation: bool
    clash: bool
    tooltip: str
    dimmed: bool = False


@dataclass(frozen=True)
class GridFilters:
    day: str | None = None
    course_type: str | None = None
    rank: str | None = None
    employment: str | None = None
    building: str | None = None
    show_context: bool = False


@dataclass(frozen=True)
class GridModel:
    view: Literal["section", "teacher", "room"]
    entity_id: str
    days: tuple[str, ...]
    period_labels: tuple[str, ...]
    cells: dict[tuple[int, int], list[CellEntry]]
    shaded: dict[tuple[int, int], str]
    dimmed_events: frozenset[str]


@dataclass(frozen=True)
class Badge:
    verified: bool
    message: str
    rows: list[dict]


def _matches_filters(problem: Problem, event, room, filters: GridFilters | None) -> bool:
    if filters is None:
        return True
    teacher = problem.dataset.teachers[event.teacher_id]
    if filters.course_type and event.course_type != filters.course_type:
        return False
    if filters.rank and teacher.rank != filters.rank:
        return False
    if filters.employment and teacher.employment != filters.employment:
        return False
    if filters.building and room.building != filters.building:
        return False
    return True


def _tooltip(problem: Problem, solution: Solution, event_idx: int) -> str:
    event = problem.events[event_idx]
    start, room_idx = solution.placements[event_idx]
    day_idx, period = problem.config.day_period(start)
    lines = [
        f"{event.course_id}: {problem.dataset.courses[event.course_id].title}",
        f"Teacher: {problem.dataset.teachers[event.teacher_id].name} ({event.teacher_id})",
        f"Room: {problem.room_ids[room_idx]}",
        f"Sections: {', '.join(event.section_ids)}",
        f"Day/period: {problem.config.days[day_idx]} {problem.config.slot_labels[period]}",
        f"Duration: {event.duration} period(s)",
    ]
    for note in _cached_explain_event(problem, solution, event_idx)[:8]:
        prefix = f"{note.term} [{note.kind}]"
        amount = f" ({note.amount:.3f})" if note.amount is not None else ""
        lines.append(f"{prefix}{amount}: {note.message}")
    return "\n".join(lines)


def build_grid(
    problem: Problem,
    solution: Solution,
    view: Literal["section", "teacher", "room"],
    entity_id: str,
    filters: GridFilters | None = None,
    verification: VerificationReport | None = None,
) -> GridModel:
    """Build the pure grid model for one section, teacher or room."""

    config = problem.config
    periods = config.slots_per_day
    cells: dict[tuple[int, int], list[CellEntry]] = {}
    dimmed: set[str] = set()
    violation_slots: set[tuple[str, int]] = set()
    violations_without_slot: set[str] = set()
    if verification is not None:
        for violation in verification.violations:
            if violation.slot is None:
                violations_without_slot.update(violation.event_ids)
            else:
                violation_slots.update((event_id, violation.slot) for event_id in violation.event_ids)
    for idx, event in enumerate(problem.events):
        start, room_idx = solution.placements[idx]
        room = problem.dataset.rooms[problem.room_ids[room_idx]]
        if view == "section":
            selected = entity_id in event.section_ids
        elif view == "teacher":
            selected = event.teacher_id == entity_id
        else:
            selected = problem.room_ids[room_idx] == entity_id
        if not selected:
            continue
        keep = _matches_filters(problem, event, room, filters)
        day_name = config.days[start // periods]
        if filters is not None and filters.day and filters.day != day_name:
            keep = False
        if not keep:
            if filters is not None and filters.show_context:
                dimmed.add(event.event_id)
            else:
                continue
        tooltip = _tooltip(problem, solution, idx)
        for offset in range(event.duration):
            slot = start + offset
            day_idx, period = divmod(slot, periods)
            entry = CellEntry(
                event_id=event.event_id,
                course_id=event.course_id,
                title=problem.dataset.courses[event.course_id].title,
                teacher=problem.dataset.teachers[event.teacher_id].name,
                room=problem.room_ids[room_idx],
                sections=tuple(event.section_ids),
                kind="lab" if event.course_type == "lab" else "lecture",
                span=event.duration if offset == 0 else 1,
                is_continuation=offset > 0,
                clash=(event.event_id in violations_without_slot or (event.event_id, slot) in violation_slots),
                tooltip=tooltip,
                dimmed=not keep,
            )
            cells.setdefault((day_idx, period), []).append(entry)
    # Mark every occupied cell involved in a verified hard incident; multiple
    # entries in one visible cell are also a clash even without a report.
    for key, entries in list(cells.items()):
        if len(entries) > 1:
            cells[key] = [replace(entry, clash=True) for entry in entries]

    shaded: dict[tuple[int, int], str] = {}
    for slot in config.friday_break_slots:
        shaded[divmod(slot, periods)] = "friday_break"
    for slot in config.reserved_blocks:
        shaded[divmod(slot, periods)] = "reserved"
    if view == "teacher":
        for slot in range(config.total_slots):
            if problem.dataset.status_for(entity_id, slot) == "blocked":
                shaded[(slot // periods, slot % periods)] = "blocked"
    if view == "room" and entity_id in problem.dataset.rooms:
        for slot in problem.dataset.rooms[entity_id].closed_slots:
            shaded[divmod(slot, periods)] = "closed"

    return GridModel(
        view=view,
        entity_id=entity_id,
        days=tuple(config.days),
        period_labels=tuple(config.slot_labels),
        cells=cells,
        shaded=shaded,
        dimmed_events=frozenset(dimmed),
    )


def entity_choices(problem: Problem, view: Literal["section", "teacher", "room"]) -> list[tuple[str, str]]:
    """Return stable ids and human-readable labels for the entity selector."""
    if view == "section":
        return [
            (sid, f"{sid} · {problem.dataset.sections[sid].program} {problem.dataset.sections[sid].semester}")
            for sid in problem.section_ids
        ]
    if view == "teacher":
        return [
            (tid, f"{tid} · {problem.dataset.teachers[tid].name} ({problem.dataset.teachers[tid].rank})")
            for tid in problem.teacher_ids
        ]
    return [
        (rid, f"{rid} · {problem.dataset.rooms[rid].type}, {problem.dataset.rooms[rid].capacity} seats")
        for rid in problem.room_ids
    ]


def _rows(problem: Problem, solution: Solution, event_ids: Sequence[str] | None = None) -> list[dict[str, object]]:
    wanted = set(event_ids) if event_ids is not None else None
    rows = []
    for idx, event in enumerate(sorted(problem.events, key=lambda item: item.event_id)):
        if wanted is not None and event.event_id not in wanted:
            continue
        actual_idx = problem.event_index[event.event_id]
        start, room_idx = solution.placements[actual_idx]
        day_idx, period = problem.config.day_period(start)
        rows.append(
            {
                "event_id": event.event_id,
                "offering_id": event.offering_id,
                "course_id": event.course_id,
                "course_title": problem.dataset.courses[event.course_id].title,
                "sections": ";".join(event.section_ids),
                "teacher_id": event.teacher_id,
                "teacher_name": problem.dataset.teachers[event.teacher_id].name,
                "room_id": problem.room_ids[room_idx],
                "day": problem.config.days[day_idx],
                "start_period": period,
                "start_label": problem.config.slot_labels[period],
                "duration": event.duration,
                "course_type": event.course_type,
            }
        )
    return rows


def _csv_bytes(rows: list[dict[str, object]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def export_full_csv(problem: Problem, solution: Solution) -> str:
    """Return the fixed-column, sorted event export with an Excel BOM."""

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(_rows(problem, solution))
    return "\ufeff" + buffer.getvalue()


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "entity"


def export_zip_by_entity(problem: Problem, solution: Solution, by: Literal["section", "teacher"]) -> bytes:
    """Return a ZIP with one CSV per section or per teacher."""

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        if by == "section":
            entities = problem.section_ids
            selector = lambda event, entity: entity in event.section_ids  # noqa: E731
        else:
            entities = problem.teacher_ids
            selector = lambda event, entity: event.teacher_id == entity  # noqa: E731
        for entity in entities:
            ids = [event.event_id for event in problem.events if selector(event, entity)]
            archive.writestr(f"{_safe_name(entity)}.csv", _csv_bytes(_rows(problem, solution, ids)))
    return buffer.getvalue()


def _figure(grid: GridModel):
    rows = len(grid.period_labels)
    cols = len(grid.days)
    fig, ax = plt.subplots(figsize=(max(7, cols * 1.7), max(4, rows * 0.9)))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.set_axis_off()
    for day_idx, day in enumerate(grid.days):
        ax.text(day_idx + 0.5, rows + 0.15, day, ha="center", va="bottom", fontsize=9, fontweight="bold")
    for period_idx, label in enumerate(grid.period_labels):
        ax.text(-0.05, rows - period_idx - 0.5, label, ha="right", va="center", fontsize=8)
    for day_idx in range(cols):
        for period_idx in range(rows):
            y = rows - period_idx - 1
            key = (day_idx, period_idx)
            entries = grid.cells.get(key, [])
            shade = grid.shaded.get(key)
            if entries:
                entry = entries[0]
                colour = PALETTE["clash"] if any(item.clash for item in entries) else PALETTE[entry.kind]
                text = "CLASH" if any(item.clash for item in entries) else f"{entry.course_id}\n{entry.room}"
            else:
                colour = PALETTE.get(shade or "", "#ffffff")
                text = (shade or "").replace("_", " ")
            ax.add_patch(Rectangle((day_idx, y), 1, 1, facecolor=colour, edgecolor="#9ca3af", linewidth=0.5, alpha=0.85 if entries else 0.55))
            if text:
                ax.text(day_idx + 0.5, y + 0.5, text, ha="center", va="center", fontsize=6.5, color="white" if entries else "#374151", wrap=True)
    ax.set_title(f"{grid.view.title()} view: {grid.entity_id}", fontsize=10)
    return fig


def render_grid_png(grid: GridModel) -> bytes:
    """Render the shared grid model to a PNG byte stream."""
    fig = _figure(grid)
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    finally:
        plt.close(fig)
    return buffer.getvalue()


def render_grid_pdf(grid: GridModel) -> bytes:
    """Render the shared grid model to a PDF byte stream."""
    fig = _figure(grid)
    buffer = io.BytesIO()
    try:
        fig.savefig(buffer, format="pdf", bbox_inches="tight")
    finally:
        plt.close(fig)
    return buffer.getvalue()


def verification_badge(verification: VerificationReport | None, problem: Problem | None = None) -> Badge:
    """Return a badge that is true only for a genuinely feasible timetable."""

    if verification is None:
        return Badge(False, "Not verified: run verification first.", [])
    if verification.is_feasible:
        return Badge(True, "Verified: 0 hard violations", [])
    rows = []
    for violation in verification.violations:
        slot_label = ""
        if problem is not None and violation.slot is not None:
            day_idx, period = problem.config.day_period(violation.slot)
            slot_label = f"{problem.config.days[day_idx]} {problem.config.slot_labels[period]}"
        rows.append(
            {
                "constraint_id": violation.constraint_id,
                "event_ids": ", ".join(violation.event_ids),
                "slot": violation.slot,
                "slot_label": slot_label,
                "detail": violation.detail,
            }
        )
    return Badge(False, f"Not feasible: {verification.hard_violations} hard violations", rows)


__all__ = [
    "Badge",
    "CellEntry",
    "GridFilters",
    "GridModel",
    "build_grid",
    "entity_choices",
    "export_full_csv",
    "export_zip_by_entity",
    "render_grid_pdf",
    "render_grid_png",
    "verification_badge",
]
