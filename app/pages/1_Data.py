"""Page 1: Data — upload, validate, summarise and choose weights."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import render_banner, render_validation_table  # noqa: E402
from app.services.data_service import (  # noqa: E402
    SAMPLE_DATASETS,
    build_problem_safe,
    load_sample,
    load_uploads,
    load_zip,
    override_allowed,
    report_to_csv,
    summary_card,
    teacher_load_table,
)
from app.state import apply_weights, clear_dataset, get_state, set_dataset, set_problem  # noqa: E402
from timetabler.constraints import PROFILES  # noqa: E402
from timetabler.experiments import dataset_fingerprint  # noqa: E402

st.set_page_config(page_title="Data", page_icon="📂", layout="wide")
state = get_state()
st.title("1 · Data")


def _apply_outcome(outcome) -> None:
    if outcome.error:
        render_banner("error", outcome.error)
    if outcome.ignored_files:
        st.caption("Ignored files: " + ", ".join(outcome.ignored_files))
    if outcome.dataset is not None:
        fingerprint = dataset_fingerprint(outcome.dataset)
        set_dataset(
            state,
            outcome.dataset,
            outcome.report,
            st.session_state.get("loaded_sample_id") or "upload",
            fingerprint,
        )
        problem, explanations, error = build_problem_safe(outcome.dataset)
        if problem is not None:
            set_problem(state, problem)
            st.session_state["problem_explanations"] = []
            st.session_state["problem_error"] = None
        else:
            st.session_state["problem_explanations"] = explanations
            st.session_state["problem_error"] = error
    elif outcome.report is not None:
        # A failed replacement must not leave the previous valid dataset live.
        clear_dataset(state, outcome.report)
    elif outcome.dataset is None:
        clear_dataset(state)


left, right = st.columns([2, 1])
with left:
    st.subheader("Load a sample")
    sample_id = st.selectbox("Sample dataset", list(SAMPLE_DATASETS), key="sample_id")
    if st.button("Load sample dataset", type="primary"):
        st.session_state["loaded_sample_id"] = sample_id
        _apply_outcome(load_sample(sample_id))

    st.subheader("Upload a bundle")
    uploads = st.file_uploader(
        "CSV files or one ZIP",
        accept_multiple_files=True,
        help="Only the whitelisted dataset files are used; unknown files are listed and ignored.",
    )
    if uploads and st.button("Load uploaded files"):
        st.session_state["loaded_sample_id"] = None
        if len(uploads) == 1 and uploads[0].name.lower().endswith(".zip"):
            _apply_outcome(load_zip(uploads[0].getvalue()))
        else:
            _apply_outcome(load_uploads({item.name: item.getvalue() for item in uploads}))
with right:
    st.subheader("Status")
    st.write(f"Dataset: **{state.dataset_id or 'none'}**")
    if state.report is not None:
        st.write(f"Errors / warnings / infos: **{state.report.error_count} / {state.report.warn_count} / {state.report.info_count}**")
    if state.report is not None and state.report.error_count > 0:
        render_banner("error", "Solve is disabled until the validation errors are fixed.")
    if override_allowed(state.dataset, state.report, state.base_problem) and state.report and state.report.error_count > 0:
        state.override_errors = st.checkbox("Solve despite validation errors — for experiments only", value=state.override_errors)

if state.report is not None:
    st.subheader("Validation")
    render_validation_table(state.report)
    st.download_button("Download validation CSV", report_to_csv(state.report), file_name="validation_report.csv", mime="text/csv")

if state.dataset is not None:
    st.subheader("Summary")
    problem = state.base_problem
    card = summary_card(state.dataset, state.report, problem)
    metrics = st.columns(6)
    labels = [
        ("Courses", "courses"), ("Sections", "sections"), ("Teachers", "teachers"),
        ("Rooms", "rooms"), ("Offerings", "offerings"), ("Events", "events"),
    ]
    for column, (label, key) in zip(metrics, labels):
        column.metric(label, card.get(key) if card.get(key) is not None else "—")
    st.caption(
        f"Lecture rooms: {card['lecture_rooms']} · Lab rooms: {card['lab_rooms']} · "
        f"Overall utilisation: {card['overall_utilization']:.1%}" if isinstance(card.get("overall_utilization"), float) else ""
    )
    if card.get("search_space_label"):
        st.write(f"Search-space estimate: **{card['search_space_label']}** candidates (product of legal domains).")
    if st.session_state.get("problem_error"):
        render_banner("error", f"Could not build a problem: {st.session_state['problem_error']}")
        rows = st.session_state.get("problem_explanations") or []
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)

    st.subheader("Teacher load")
    load = teacher_load_table(state.dataset)
    st.dataframe(load, use_container_width=True, hide_index=True)
    flagged = load[load["demanded"] > load["available"]]
    if not flagged.empty:
        st.warning("Teachers with demanded > available slots: " + ", ".join(flagged["teacher_id"].tolist()))

    st.subheader("Objective weights")
    if state.base_problem is not None:
        profiles = list(PROFILES)
        choice = st.selectbox("Profile", profiles + ["custom"], index=(profiles + ["custom"]).index(state.weights_profile) if state.weights_profile in profiles + ["custom"] else 0)
        if choice == "custom":
            custom = {}
            columns = st.columns(3)
            for index, term in enumerate(f"S{i}" for i in range(1, 12)):
                with columns[index % 3]:
                    custom[term] = st.number_input(term, min_value=0.0, value=float(state.weights.get(term, 0.0)), step=1.0, key=f"w-{term}")
            weights = custom
        else:
            weights = dict(PROFILES[choice])
            st.caption("Hard weight is fixed at " + str(state.base_problem.config.hard_weight))
        if st.button("Apply weights"):
            try:
                apply_weights(state, choice if choice != "custom" else "custom", weights)
                st.success(f"Applied {state.weights_profile} weights.")
                st.rerun()
            except ValueError as exc:
                render_banner("error", str(exc))
    else:
        st.caption("Weights are available once a problem can be built.")
