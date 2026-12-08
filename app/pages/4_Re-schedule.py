"""Page 4: Re-schedule — declare a disruption, repair and apply versions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import render_grid_html  # noqa: E402
from app.config import HOSTED_EVALUATION_CAP, HOSTED_TIME_CAP_S  # noqa: E402
from app.services.repair_service import build_disruption, issues_frame, preview, result_tables, run_repair  # noqa: E402
from app.services.view_service import build_grid  # noqa: E402
from app.state import adopt_solution, get_state, refresh_verification, require  # noqa: E402
from timetabler.repair import diff_to_csv, full_resolve  # noqa: E402

st.set_page_config(page_title="Re-schedule", page_icon="🛠️", layout="wide")
state = get_state()
st.title("4 · Re-schedule")
require(state, "problem", "solution", "versions")

problem = state.problem
solution = state.solution


def _restore(version) -> None:
    state.problem = version.problem
    state.base_problem = version.problem
    state.dataset = version.problem.dataset
    state.solution = version.solution.clone()
    state.solution_label = version.label
    state.weights = dict(version.problem.config.weights)
    refresh_verification(state)
    st.session_state["last_repair"] = None


st.subheader("Versions")
st.dataframe(
    [
        {"version": version.version, "label": version.label, "parent": version.parent}
        for version in state.versions.history()
    ],
    use_container_width=True,
    hide_index=True,
)
undo_col, redo_col = st.columns(2)
if undo_col.button("Undo", disabled=len(state.versions.history()) == 0):
    version = state.versions.undo()
    if version is not None:
        _restore(version)
        st.rerun()
if redo_col.button("Redo"):
    version = state.versions.redo()
    if version is not None:
        _restore(version)
        st.rerun()

st.subheader("Declare a disruption")
kind = st.selectbox("Type", ["teacher_unavailable", "room_closed"], format_func=lambda value: "Teacher unavailable" if value == "teacher_unavailable" else "Room closed")
if kind == "teacher_unavailable":
    entity = st.selectbox("Teacher", problem.teacher_ids, format_func=lambda value: f"{value} · {problem.dataset.teachers[value].name}")
else:
    entity = st.selectbox("Room", problem.room_ids, format_func=lambda value: f"{value} · {problem.dataset.rooms[value].building}")
scope = st.radio("Scope", ["whole_week", "days", "days_periods"], horizontal=True, format_func=lambda value: {"whole_week": "Whole week", "days": "Selected days", "days_periods": "Days + periods"}[value])
days = None
periods = None
if scope != "whole_week":
    days = st.multiselect("Days", problem.config.days, default=problem.config.days[:1])
if scope == "days_periods":
    labels = list(problem.config.slot_labels)
    chosen = st.multiselect("Periods", labels, default=labels[:1])
    periods = [labels.index(label) for label in chosen]

try:
    disruption = build_disruption(problem, kind, entity, scope, days, periods)
except ValueError as exc:
    disruption = None
    st.error(str(exc))

if disruption is not None:
    st.caption(disruption.label)
    if st.button("Preview impact"):
        pv = preview(problem, solution, disruption)
        st.session_state["repair_preview"] = pv
    pv = st.session_state.get("repair_preview")
    if pv is not None:
        st.write(f"Directly hit events: **{pv.count}**")
        if pv.by_section:
            st.dataframe([{"section": key, "events": value} for key, value in pv.by_section.items()], use_container_width=True, hide_index=True)

    with st.expander("Repair parameters", expanded=False):
        columns = st.columns(3)
        lam = columns[0].number_input("Lambda perturbation", min_value=0.0, value=20.0, step=1.0)
        max_level = columns[1].selectbox("Max level", [1, 2, 3], index=2)
        seed = columns[2].number_input("Seed", min_value=0, value=0, step=1)
        params = {"lambda_perturbation": float(lam), "max_level": int(max_level)}

    if st.button("Run repair", type="primary"):
        with st.spinner("Repairing…"):
            state.last_repair = run_repair(problem, solution, disruption, params, int(seed))
        st.rerun()

result = state.last_repair
if result is not None:
    tables = result_tables(result)
    metrics = tables["metrics"]
    if result.status == "repaired":
        st.success(f"Repaired at level {result.level_reached}.")
    elif result.status == "no_op":
        st.info("No event needed to move.")
    elif result.status == "partial":
        st.warning("Partial repair: some events could not be placed.")
    else:
        st.error("Repair is impossible for this disruption.")
    columns = st.columns(6)
    columns[0].metric("Moved events", metrics["moved_count"])
    columns[1].metric("Moved fraction", f"{metrics['moved_fraction']:.1%}")
    columns[2].metric("Perturbation", f"{metrics['perturbation']:.2f}")
    columns[3].metric("Soft before", f"{metrics['soft_before']:.3f}")
    columns[4].metric("Soft after", "—" if metrics["soft_after"] is None else f"{metrics['soft_after']:.3f}")
    columns[5].metric("Runtime", f"{metrics['runtime_s']:.3f}s")
    st.caption("`delta_soft` uses the problem's own normalisers; levels differ in how much they may change.")
    for warning in metrics["warnings"]:
        st.warning(warning)
    if not tables["changes"].empty:
        st.subheader("Changed events")
        st.dataframe(tables["changes"], use_container_width=True, hide_index=True)
        st.download_button("Export diff CSV", diff_to_csv(result.changes), file_name="repair_diff.csv", mime="text/csv")
    if not tables["unplaceable"].empty:
        st.subheader("Unplaceable events")
        st.dataframe(tables["unplaceable"], use_container_width=True, hide_index=True)
    if not tables["issues"].empty:
        st.subheader("Pre-check issues")
        st.dataframe(tables["issues"], use_container_width=True, hide_index=True)

    if result.status in {"repaired", "no_op"} and result.new_problem is not None and result.solution is not None:
        st.subheader("Before / after")
        view = st.radio("Diff view", ["section", "teacher", "room"], horizontal=True, index=0)
        choices = problem.section_ids if view == "section" else problem.teacher_ids if view == "teacher" else problem.room_ids
        entity = st.selectbox("Diff entity", choices)
        left, right = st.columns(2)
        with left:
            st.caption("Before")
            render_grid_html(build_grid(problem, solution, view, entity))
        with right:
            st.caption("After")
            render_grid_html(build_grid(result.new_problem, result.solution, view, entity))
        if st.button("Apply repair"):
            version = state.versions.apply(result)
            _restore(version)
            st.success(f"Applied {version.label}. The disrupted dataset/problem is now current.")
            st.rerun()

    if result.status == "partial" or result.suggested_action == "full_resolve":
        if st.button("Run full re-solve from current timetable"):
            caps = (
                {"max_evaluations": HOSTED_EVALUATION_CAP, "time_budget_s": HOSTED_TIME_CAP_S}
                if state.hosted
                else None
            )
            with st.spinner("Re-solving the whole timetable…"):
                state.last_repair = full_resolve(problem, solution, disruption, algorithm="sa", params=caps, warm_start=True, seed=int(seed))
            st.rerun()
