"""Reusable UI components.

``render_grid_html`` is the single audited HTML injection site.  Every dynamic
value is escaped before it reaches the markup, and colour is always paired with
a text label so the grid is readable without colour.
"""

from __future__ import annotations

import html
from dataclasses import replace

import pandas as pd
import streamlit as st

from timetabler.constraints import CostBreakdown
from timetabler.data import ValidationReport

from app.services.view_service import GridModel
from app.services.data_service import issues_dataframe


def render_banner(kind: str, message: str) -> None:
    if kind == "success":
        st.success(message)
    elif kind == "warning":
        st.warning(message)
    elif kind == "error":
        st.error(message)
    else:
        st.info(message)


def render_validation_table(report: ValidationReport | None, *, key: str = "validation") -> pd.DataFrame:
    frame = issues_dataframe(report)
    if frame.empty:
        st.caption("No validation issues.")
        return frame
    levels = sorted(frame["level"].unique().tolist())
    selected = st.multiselect("Filter level", levels, default=levels, key=f"{key}-levels")
    search = st.text_input("Search", key=f"{key}-search")
    view = frame[frame["level"].isin(selected)]
    if search:
        mask = view.apply(lambda row: search.lower() in " ".join(str(value) for value in row.values).lower(), axis=1)
        view = view[mask]
    st.dataframe(view, use_container_width=True, hide_index=True)
    return view


def render_cost_bars(breakdown: CostBreakdown) -> None:
    frame = pd.DataFrame(
        {"term": list(breakdown.soft_weighted), "weighted": list(breakdown.soft_weighted.values())}
    ).set_index("term")
    st.bar_chart(frame)


def _clashing(entry):
    return replace(entry, clash=True)


def _cell_html(entry, rowspan: int) -> str:
    label = "LAB" if entry.kind == "lab" else "LEC"
    clash = " · CLASH" if entry.clash else ""
    title = html.escape(entry.tooltip, quote=True)
    body = (
        f"<strong>{html.escape(entry.course_id)}</strong>{clash}<br>"
        f"{html.escape(entry.title)}<br><span>{label}</span> · {html.escape(entry.room)}<br>"
        f"<span>{html.escape(entry.teacher)}</span>"
    )
    klass = "cell clash" if entry.clash else f"cell {entry.kind}"
    if entry.dimmed:
        klass += " dimmed"
    return (
        f'<td class="{klass}" rowspan="{rowspan}" title="{title}">'
        f"{body}</td>"
    )


def render_grid_html(grid: GridModel) -> str:
    """Render the grid as escaped HTML and write it to Streamlit."""

    rows: list[str] = []
    skip_until: dict[int, int] = {}
    for period_idx, period_label in enumerate(grid.period_labels):
        cells: list[str] = []
        for day_idx, _day in enumerate(grid.days):
            if period_idx <= skip_until.get(day_idx, -1):
                continue
            key = (day_idx, period_idx)
            all_entries = grid.cells.get(key, [])
            clash_here = any(entry.clash for entry in all_entries)
            # Continuation cells are normally consumed by a rowspan above. If
            # a clash prevented that merge, keep the continuation visible.
            entries = list(all_entries)
            if not entries:
                shade = grid.shaded.get(key)
                if shade:
                    cells.append(f'<td class="cell shade {shade}">{html.escape(shade.replace("_", " "))}</td>')
                else:
                    cells.append('<td class="cell empty"></td>')
                continue
            span = 1
            if len(entries) == 1 and entries[0].span > 1:
                candidate = entries[0]
                safe = True
                for offset in range(1, candidate.span):
                    covered = grid.cells.get((day_idx, period_idx + offset), [])
                    if len(covered) != 1 or covered[0].event_id != candidate.event_id or covered[0].clash:
                        safe = False
                        break
                if safe:
                    span = candidate.span
                    skip_until[day_idx] = period_idx + span - 1
            if clash_here:
                entries = [entry if entry.clash else _clashing(entry) for entry in entries]
            if len(entries) == 1:
                cells.append(_cell_html(entries[0], span))
            else:
                stack = []
                for entry in entries:
                    style = ' style="opacity:0.35"' if entry.dimmed else ""
                    label = "LAB" if entry.kind == "lab" else "LEC"
                    stack.append(
                        f"<div{style}><strong>{html.escape(entry.course_id)}</strong> · CLASH<br>"
                        f"{html.escape(entry.title)}<br><span>{label}</span> · {html.escape(entry.room)} · "
                        f"{html.escape(entry.teacher)}</div>"
                    )
                labels = "".join(stack)
                title = html.escape("\n---\n".join(entry.tooltip for entry in entries), quote=True)
                cells.append(f'<td class="cell clash" title="{title}">{labels}</td>')
        rows.append(f'<tr><th class="period">{html.escape(period_label)}</th>{"".join(cells)}</tr>')
    header = "".join(f"<th>{html.escape(day)}</th>" for day in grid.days)
    legend = (
        '<div class="legend">'
        '<span class="key lecture">LEC lecture</span>'
        '<span class="key lab">LAB lab</span>'
        '<span class="key clash">CLASH overlap</span>'
        '<span class="key shade friday_break">Friday break</span>'
        '<span class="key shade reserved">Reserved</span>'
        '<span class="key shade blocked">Teacher blocked</span>'
        '<span class="key shade closed">Room closed</span>'
        "</div>"
    )
    markup = f"""
    <style>
      table.tt-grid {{ border-collapse: collapse; width: 100%; font-size: 0.78rem; }}
      table.tt-grid th, table.tt-grid td {{ border: 1px solid #c7d2da; padding: 3px; vertical-align: top; }}
      table.tt-grid th {{ background: #e6eef3; text-align: center; }}
      table.tt-grid th.period {{ width: 70px; }}
      td.cell {{ min-width: 95px; }}
      td.lecture {{ background: #d9edf5; }}
      td.lab {{ background: #f6e0d2; }}
      td.clash {{ background: #f7d7d5; border: 2px solid #b3261e; }}
      td.dimmed {{ opacity: 0.35; }}
      td.empty {{ background: #ffffff; }}
      td.friday_break {{ background: #e8eef2; }}
      td.reserved {{ background: #f4ead5; }}
      td.blocked {{ background: #eeeeee; }}
      td.closed {{ background: #f7dede; }}
      .legend {{ margin-top: 6px; display: flex; flex-wrap: wrap; gap: 10px; font-size: 0.75rem; }}
      .legend .key {{ padding: 2px 6px; border: 1px solid #c7d2da; }}
      .legend .lecture {{ background: #d9edf5; }}
      .legend .lab {{ background: #f6e0d2; }}
      .legend .clash {{ background: #f7d7d5; }}
      .legend .friday_break {{ background: #e8eef2; }}
      .legend .reserved {{ background: #f4ead5; }}
      .legend .blocked {{ background: #eeeeee; }}
      .legend .closed {{ background: #f7dede; }}
    </style>
    <table class="tt-grid">
      <thead><tr><th class="period">Period</th>{header}</tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    {legend}
    """
    st.markdown(markup, unsafe_allow_html=True)
    return markup


__all__ = ["render_banner", "render_cost_bars", "render_grid_html", "render_validation_table"]
