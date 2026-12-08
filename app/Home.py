"""Streamlit entry point: status panel and five-step navigation."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.config import PALETTE, is_hosted, runs_dir  # noqa: E402
from app.state import get_state  # noqa: E402
from app.services.view_service import verification_badge  # noqa: E402
from timetabler.experiments import list_runs  # noqa: E402

st.set_page_config(page_title="University Timetable", page_icon="🗓️", layout="wide")
st.session_state.setdefault("owner", uuid.uuid4().hex)

state = get_state()
st.title("Intelligent University Timetable Scheduling")
st.caption("GA and SA share one model, one evaluator, one verifier and one repair engine.")

if state.hosted or is_hosted():
    st.info("Hosted mode is active: time and evaluation budgets are capped, and one run is allowed at a time.")

steps = [
    ("1 Data", state.dataset is not None, "Load and validate a dataset."),
    ("2 Solve", state.solution is not None, "Run GA or SA and adopt a timetable."),
    ("3 View & Export", state.verification is not None, "Inspect the grid and export files."),
    ("4 Re-schedule", state.versions is not None, "Repair a disruption with minimal change."),
    ("5 Analytics", False, "Compare runs, fairness and utilisation."),
]
columns = st.columns(5)
for column, (label, done, help_text) in zip(columns, steps):
    with column:
        st.metric(label, "done" if done else "pending", help=help_text)

st.subheader("Current state")
left, right = st.columns(2)
with left:
    st.write(f"**Dataset:** {state.dataset_id or 'none'}")
    if state.dataset is not None:
        st.write(f"**Courses / sections / teachers:** {len(state.dataset.courses)} / {len(state.dataset.sections)} / {len(state.dataset.teachers)}")
    st.write(f"**Weights profile:** {state.weights_profile}")
with right:
    st.write(f"**Timetable:** {state.solution_label or 'none'}")
    badge = verification_badge(state.verification, state.problem)
    if badge.verified:
        st.success(badge.message)
    elif state.verification is not None:
        st.error(badge.message)
    else:
        st.caption("No timetable has been verified yet.")
    records = list_runs(runs_dir())
    st.write(f"**Saved runs:** {len(records)}")

st.subheader("Pages")
st.page_link("pages/1_Data.py", label="1 Data — load, validate and weight", icon="📂")
st.page_link("pages/2_Solve.py", label="2 Solve — GA / SA with Stop", icon="🧬")
st.page_link("pages/3_View_and_Export.py", label="3 View & Export — grid and files", icon="🗓️")
st.page_link("pages/4_Re-schedule.py", label="4 Re-schedule — disruption repair", icon="🛠️")
st.page_link("pages/5_Analytics.py", label="5 Analytics — history, fairness, utilisation", icon="📊")

st.divider()
st.caption(
    "Run locally with `streamlit run app/Home.py`. "
    "On a hosted instance the `runs/` directory is ephemeral; download records you need."
)
st.caption("LEC = theory; LAB = laboratory; CLASH = hard overlap. Colours are always paired with these labels.")
