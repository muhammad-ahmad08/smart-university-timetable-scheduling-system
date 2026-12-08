"""Page 3: View & Export — section/teacher/room grids, details and files."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.components import render_grid_html  # noqa: E402
from app.services.view_service import (  # noqa: E402
    GridFilters,
    build_grid,
    entity_choices,
    export_full_csv,
    export_zip_by_entity,
    render_grid_pdf,
    render_grid_png,
    verification_badge,
)
from app.state import get_state, require  # noqa: E402
from timetabler.constraints import explain_event  # noqa: E402

st.set_page_config(page_title="View & Export", page_icon="🗓️", layout="wide")
state = get_state()
st.title("3 · View & Export")
require(state, "problem", "solution")

problem = state.problem
solution = state.solution
config = problem.config

badge = verification_badge(state.verification, problem)
if badge.verified:
    st.success(badge.message)
else:
    st.error(badge.message)
    if badge.rows:
        st.dataframe(badge.rows, use_container_width=True, hide_index=True)

view_label = st.radio("View", ["section", "teacher", "room"], horizontal=True, format_func=lambda value: value.title())
view = view_label
choices = entity_choices(problem, view)
entity = st.selectbox("Entity", [value for value, _ in choices], format_func=dict(choices).get)

with st.expander("Filters", expanded=False):
    columns = st.columns(5)
    day = columns[0].selectbox("Day", ["All", *config.days])
    course_type = columns[1].selectbox("Type", ["All", "lecture", "lab"])
    ranks = sorted({teacher.rank for teacher in problem.dataset.teachers.values()})
    employments = sorted({teacher.employment for teacher in problem.dataset.teachers.values()})
    rank = columns[2].selectbox("Rank", ["All", *ranks])
    employment = columns[3].selectbox("Employment", ["All", *employments])
    buildings = sorted({room.building for room in problem.dataset.rooms.values()})
    building = columns[4].selectbox("Building", ["All", *buildings])
    show_context = st.checkbox("Show filtered events dimmed for context", value=False)

filters = GridFilters(
    day=None if day == "All" else day,
    course_type=None if course_type == "All" else course_type,
    rank=None if rank == "All" else rank,
    employment=None if employment == "All" else employment,
    building=None if building == "All" else building,
    show_context=show_context,
)
grid = build_grid(problem, solution, view, entity, filters=filters, verification=state.verification)
render_grid_html(grid)

rows = []
for idx, event in enumerate(problem.events):
    include = (
        (view == "section" and entity in event.section_ids)
        or (view == "teacher" and event.teacher_id == entity)
        or (view == "room" and problem.room_ids[solution.placements[idx][1]] == entity)
    )
    if not include:
        continue
    start, room_idx = solution.placements[idx]
    day_idx, period = config.day_period(start)
    rows.append(
        {
            "event_id": event.event_id,
            "course": f"{event.course_id} · {problem.dataset.courses[event.course_id].title}",
            "teacher": problem.dataset.teachers[event.teacher_id].name,
            "room": problem.room_ids[room_idx],
            "day": config.days[day_idx],
            "period": config.slot_labels[period],
            "duration": event.duration,
            "type": event.course_type,
        }
    )
frame = pd.DataFrame(rows)
st.subheader("Events")
selection = st.dataframe(frame, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row")
if selection and selection.get("selection", {}).get("rows"):
    row = rows[selection["selection"]["rows"][0]]
    event_idx = problem.event_index[row["event_id"]]
    st.subheader(f"Details: {row['event_id']}")
    notes = explain_event(problem, solution, event_idx)
    st.write(
        {
            "hard": [note.__dict__ for note in notes if note.kind == "hard"],
            "exact": [note.__dict__ for note in notes if note.kind == "exact"],
            "context": [note.__dict__ for note in notes if note.kind == "context"],
        }
    )
    st.dataframe(
        [
            {
                "term": note.term,
                "kind": note.kind,
                "amount": note.amount,
                "message": note.message,
                "related_events": ", ".join(note.related_events),
            }
            for note in notes
        ],
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Exports")
columns = st.columns(4)
columns[0].download_button("Full CSV", export_full_csv(problem, solution), file_name="timetable.csv", mime="text/csv")
columns[1].download_button("ZIP by section", export_zip_by_entity(problem, solution, "section"), file_name="timetable_by_section.zip", mime="application/zip")
columns[2].download_button("ZIP by teacher", export_zip_by_entity(problem, solution, "teacher"), file_name="timetable_by_teacher.zip", mime="application/zip")
columns[3].download_button("PDF (selected grid)", render_grid_pdf(grid), file_name=f"{view}_{entity}.pdf", mime="application/pdf")
st.download_button("PNG (selected grid)", render_grid_png(grid), file_name=f"{view}_{entity}.png", mime="image/png")
