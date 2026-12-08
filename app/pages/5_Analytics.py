"""Page 5: Analytics — run history, fairness, utilisation and experiments."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.config import REPO_ROOT, runs_dir  # noqa: E402
from app.services.analytics_service import (  # noqa: E402
    fairness_tables,
    load_results_csv,
    overlay_figure,
    run_history_table,
    section_gap_total,
    term_comparison,
    utilisation_tables,
)
from app.state import get_state  # noqa: E402
from timetabler.constraints import evaluate  # noqa: E402
from timetabler.experiments import list_runs  # noqa: E402

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")
state = get_state()
st.title("5 · Analytics")

history_tab, fairness_tab, utilisation_tab, experiments_tab = st.tabs(
    ["Run history", "Fairness", "Utilisation", "Experiments"]
)

with history_tab:
    records = list_runs(runs_dir())
    if not records:
        st.info("No saved runs yet. Run a solver on page 2.")
    else:
        st.dataframe(run_history_table(records), use_container_width=True, hide_index=True)
        run_ids = [record.run_id for record in records]
        selected = st.multiselect("Compare runs", run_ids, default=run_ids[: min(2, len(run_ids))])
        chosen = [record for record in records if record.run_id in selected]
        if chosen:
            x = st.radio("X axis", ["evaluations", "elapsed_s"], horizontal=True)
            st.plotly_chart(overlay_figure(chosen, runs_dir(), x=x), use_container_width=True)
            comparison = term_comparison(chosen)
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            st.download_button("Download comparison CSV", comparison.to_csv(index=False), file_name="run_comparison.csv", mime="text/csv")

with fairness_tab:
    if state.problem is None or state.solution is None:
        st.info("Adopt a timetable on page 2 to compute fairness.")
    else:
        frame, summary = fairness_tables(state.problem, state.solution)
        st.caption("Teacher-attributed: H1 teacher clashes at the hard weight, plus S2 teacher runs, S3 and S6.")
        st.dataframe(frame, use_container_width=True, hide_index=True)
        columns = st.columns(3)
        overall = summary["overall"]
        columns[0].metric("Gini", f"{overall['gini']:.3f}")
        columns[1].metric("Max / mean", f"{overall['max_mean_ratio']:.2f}")
        columns[2].metric("Teachers", overall["n"])
        st.bar_chart(frame.set_index("teacher_id")["penalty"])
        st.dataframe(
            [{"group": f"{kind}: {key}", **values} for kind in ("by_rank", "by_employment") for key, values in summary[kind].items()],
            use_container_width=True,
            hide_index=True,
        )

with utilisation_tab:
    if state.problem is None or state.solution is None:
        st.info("Adopt a timetable on page 2 to compute utilisation.")
    else:
        tables = utilisation_tables(state.problem, state.solution)
        st.subheader("Rooms")
        st.dataframe(tables["rooms"], use_container_width=True, hide_index=True)
        st.bar_chart(tables["rooms"].set_index("room_id")["utilisation"])
        st.subheader("Teachers")
        st.dataframe(tables["teachers"], use_container_width=True, hide_index=True)
        st.subheader("Section idle gaps")
        st.dataframe(tables["section_gaps"], use_container_width=True, hide_index=True)
        breakdown = evaluate(state.problem, state.solution)
        gap_total = section_gap_total(state.problem, state.solution)
        st.caption(f"S1 gaps: {gap_total} (evaluate raw S1: {breakdown.soft_raw['S1']:.0f}).")

with experiments_tab:
    results_path = REPO_ROOT / "results" / "results.csv"
    frame = load_results_csv(results_path)
    if frame.empty:
        st.info("No experiment results yet. Produce them with:\n\n`python -m timetabler.experiments run --suite all`")
    else:
        st.dataframe(frame, use_container_width=True, hide_index=True)
        st.download_button("Download results.csv", frame.to_csv(index=False), file_name="results.csv", mime="text/csv")
        figures_dir = REPO_ROOT / "results" / "figures"
        if figures_dir.is_dir():
            for path in sorted(figures_dir.glob("*")):
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    st.image(str(path), caption=path.name)
