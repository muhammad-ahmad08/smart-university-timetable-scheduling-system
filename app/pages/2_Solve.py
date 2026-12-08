"""Page 2: Solve — GA / SA parameter forms, live progress and result cards."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import render_cost_bars  # noqa: E402
from app.config import HOSTED_EVALUATION_CAP, HOSTED_TIME_CAP_S, runs_dir  # noqa: E402
from app.services.solve_service import (  # noqa: E402
    PARAM_SPECS,
    ComparisonController,
    RunController,
    RunManager,
    RunRequest,
    RunStatus,
    build_params,
    default_params,
    history_frame,
    run_comparison,
)
from app.state import adopt_solution, get_state, require  # noqa: E402
from app.services.view_service import verification_badge  # noqa: E402
from timetabler.constraints import reweight  # noqa: E402
from timetabler.data import load_dataset  # noqa: E402
from timetabler.experiments import dataset_fingerprint, list_runs, load_run, problem_dataset, save_run  # noqa: E402
from timetabler.model import build_problem  # noqa: E402

st.set_page_config(page_title="Solve", page_icon="🧬", layout="wide")
state = get_state()
st.title("2 · Solve")
require(state, "problem")


@st.cache_resource
def get_manager() -> RunManager:
    return RunManager()


owner = st.session_state.setdefault("owner", "anonymous")


def _widgets(algorithm: str) -> dict:
    values: dict = {}
    defaults = default_params(algorithm)
    skip = {"time_budget_s", "max_evaluations", "max_iterations"}
    for advanced in (False, True):
        specs = [spec for spec in PARAM_SPECS[algorithm] if spec.advanced is advanced and spec.key not in skip]
        if not specs:
            continue
        container = st.expander("Advanced parameters", expanded=False) if advanced else st.container()
        columns = container.columns(2)
        for index, spec in enumerate(specs):
            with columns[index % 2]:
                default = defaults.get(spec.key)
                key = f"{algorithm}-{spec.key}"
                if spec.kind == "choice":
                    values[spec.key] = st.selectbox(spec.label, list(spec.choices or ()), index=list(spec.choices or ()).index(default) if default in (spec.choices or ()) else 0, key=key, help=spec.help)
                elif spec.kind == "bool":
                    values[spec.key] = st.checkbox(spec.label, value=bool(default), key=key, help=spec.help)
                elif spec.kind == "int":
                    values[spec.key] = st.number_input(spec.label, min_value=int(spec.min or 0), max_value=int(spec.max or 10**9), value=int(default if default is not None else spec.min or 0), step=int(spec.step or 1), key=key, help=spec.help)
                elif spec.kind == "float":
                    values[spec.key] = st.number_input(spec.label, min_value=float(spec.min or 0.0), max_value=float(spec.max or 1e9), value=float(default if default is not None else spec.min or 0.0), step=float(spec.step or 0.01), key=key, help=spec.help)
                elif spec.kind == "optional_float":
                    enabled = st.checkbox(f"Set {spec.label}", value=default is not None, key=f"{key}-enabled", help=spec.help)
                    values[spec.key] = st.number_input(spec.label, min_value=float(spec.min or 0.0), max_value=float(spec.max or 1e9), value=float(default if default is not None else spec.min or 0.0), step=float(spec.step or 0.01), key=key, help=spec.help) if enabled else None
                elif spec.kind == "dict":
                    st.caption(spec.label)
                    mix = {}
                    for subkey, subdefault in (default or {}).items():
                        mix[subkey] = st.number_input(f"{spec.label}: {subkey}", min_value=0.0, value=float(subdefault), step=0.01, key=f"{key}-{subkey}", help=spec.help)
                    values[spec.key] = mix
    return values


if state.controller is None or state.controller.status in {RunStatus.FINISHED, RunStatus.FAILED}:
    algorithm = st.radio("Algorithm", ["ga", "sa", "both"], horizontal=True)
    selected = "ga" if algorithm == "both" else algorithm
    with st.form("solve-form"):
        columns = st.columns(3)
        with columns[0]:
            seed = st.number_input("Seed", min_value=0, value=0, step=1)
        with columns[1]:
            budget_mode = st.selectbox("Budget mode", ["wall", "evaluations"], format_func=lambda value: "Equal wall-clock (seconds)" if value == "wall" else "Equal evaluations")
        with columns[2]:
            budget_default = HOSTED_TIME_CAP_S if budget_mode == "wall" else HOSTED_EVALUATION_CAP
            budget_value = st.number_input("Budget", min_value=1.0 if budget_mode == "wall" else 1, value=budget_default, step=1.0 if budget_mode == "wall" else 1000, help="Hosted mode clamps this value.")
        form_values = _widgets(selected)
        form_values.update({"budget_mode": budget_mode, "budget_value": budget_value})
        submitted = st.form_submit_button("Start", type="primary")
    if submitted:
        try:
            if algorithm == "both":
                ga_params = build_params("ga", form_values, hosted=state.hosted)
                sa_params = build_params("sa", form_values, hosted=state.hosted)
                controllers = [
                    RunController(state.problem, RunRequest("ga", ga_params, int(seed), state.weights_profile, "comparison-GA")),
                    RunController(state.problem, RunRequest("sa", sa_params, int(seed), state.weights_profile, "comparison-SA")),
                ]
                if not get_manager().try_acquire(owner):
                    st.warning("Another run is already active in this process. Wait for it to finish.")
                else:
                    state.controller = ComparisonController(controllers)
                    state.controller.start()
                state.comparison = controllers
            else:
                params = build_params(algorithm, form_values, hosted=state.hosted)
                if not get_manager().try_acquire(owner):
                    st.warning("Another run is already active in this process. Wait for it to finish.")
                else:
                    controller = RunController(state.problem, RunRequest(algorithm, params, int(seed), state.weights_profile, algorithm.upper()), sync=False)
                    state.controller = controller
                    state.comparison = []
                    controller.start()
        except ValueError as exc:
            st.error(str(exc))

controller = state.controller


def _record(controller: RunController) -> None:
    if controller.result is None:
        return
    saved = st.session_state.setdefault("saved_ids", set())
    if controller.result is state.controller.result and getattr(controller.result, "_saved", False):
        return
    key = (controller.request.algorithm, controller.request.seed, round(controller.result.runtime_s, 3), controller.result.evaluations)
    if key in saved:
        return
    record = save_run(state.problem, controller.result, source="gui", dataset_id=state.dataset_id or "upload", weights_profile=state.weights_profile, runs_dir=runs_dir())
    saved.add(key)
    controller.run_id = record.run_id
    state.last_saved_run_id = record.run_id
    if state.solution is None and controller.result.feasible:
        adopt_solution(
            state,
            controller.result.best_solution,
            f"{controller.request.algorithm.upper()} s{controller.request.seed}",
            record.run_id,
        )


def _result_card(controller: RunController, *, compact: bool = False) -> None:
    result = controller.result
    if result is None:
        return
    badge = verification_badge(result.verification, state.problem)
    st.subheader(f"{controller.request.algorithm.upper()} result")
    columns = st.columns(6)
    columns[0].metric("Hard violations", result.best_cost.hard_violations)
    columns[1].metric("Soft cost", f"{sum(result.best_cost.soft_weighted.values()):.3f}")
    columns[2].metric("Runtime", f"{result.runtime_s:.1f}s")
    columns[3].metric("Evaluations", result.evaluations)
    columns[4].metric("Stop reason", result.stop_reason)
    columns[5].metric("Deterministic", "yes" if result.deterministic else "no")
    if badge.verified:
        st.success(badge.message)
    else:
        st.error(badge.message)
        if badge.rows:
            st.dataframe(badge.rows, use_container_width=True, hide_index=True)
    st.caption(f"Hard breakdown: {result.best_cost.hard_by_type}")
    st.caption(
        f"Full evaluations: {result.full_evaluations} · delta evaluations: {result.delta_evaluations} · "
        f"time to first feasible: {result.time_to_first_feasible_s if result.time_to_first_feasible_s is not None else 'not reached'} · "
        f"evaluations/s: {result.evaluations / result.runtime_s:.1f}" if result.runtime_s > 0 else ""
    )
    if not compact:
        render_cost_bars(result.best_cost)
    with st.expander("Adopt this timetable"):
        st.caption("Adopting resets repair versions to a new v0; the current timetable is replaced.")
        if st.button(f"Use {controller.request.algorithm.upper()} timetable", key=f"adopt-{controller.request.algorithm}"):
            adopt_solution(state, result.best_solution, f"{controller.request.algorithm.upper()} s{controller.request.seed}", getattr(controller, "run_id", state.last_saved_run_id))
            st.rerun()


@st.fragment(run_every=0.5)
def progress_panel() -> None:
    controller = state.controller
    if controller is None:
        return
    if controller.status in {RunStatus.RUNNING, RunStatus.STOPPING}:
        st.info(f"{controller.request.algorithm.upper()} · {controller.status.value} · {controller.elapsed_s:.1f}s")
        latest = controller.latest()
        if latest is not None:
            details = [
                ("Hard violations", str(latest.best_hv)),
                ("Best soft", f"{latest.best_soft:.3f}"),
                ("Evaluations", str(latest.evaluations)),
                ("Elapsed", f"{latest.elapsed_s:.1f}s"),
                ("Step", str(latest.step)),
            ]
            for key in ("temperature", "acceptance_rate", "diversity", "feasible_count"):
                if key in latest.extra:
                    label = key.replace("_", " ").title()
                    value = latest.extra[key]
                    details.append((label, f"{value:.3f}" if key in {"temperature", "acceptance_rate", "diversity"} else str(int(value))))
            columns = st.columns(min(5, len(details)))
            for index, (label, value) in enumerate(details):
                columns[index % len(columns)].metric(label, value)
        frame = history_frame(controller.events())
        if not frame.empty:
            x_axis = st.selectbox("Convergence x-axis", ["step", "evaluations", "elapsed_s"], key="progress-x")
            series = [column for column in ("best_cost", "current_cost") if column in frame]
            if x_axis in frame:
                st.line_chart(frame.set_index(x_axis)[series])
        if st.button("Stop", type="secondary"):
            controller.stop()
    elif controller.status == RunStatus.FINISHED:
        if isinstance(controller, ComparisonController):
            for item in controller.controllers:
                _record(item)
        elif controller.result is not None:
            _record(controller)
        if not isinstance(controller, ComparisonController):
            _result_card(controller)
        if st.button("New run", key="new-run"):
            state.controller = None
            state.comparison = []
            st.rerun()
        get_manager().release(owner)
    elif controller.status == RunStatus.FAILED:
        st.error(controller.error or "The solver failed.")
        get_manager().release(owner)


progress_panel()

if state.comparison:
    st.subheader("GA vs SA")
    columns = st.columns(2)
    for column, item in zip(columns, state.comparison):
        with column:
            if item.result is not None:
                _result_card(item, compact=True)
            else:
                st.info(f"{item.request.algorithm.upper()} is queued or running.")

with st.expander("Run history", expanded=False):
    records = list_runs(runs_dir())
    if not records:
        st.caption("No saved runs yet.")
    else:
        st.dataframe(
            [{"run_id": record.run_id, "algorithm": record.algorithm, "seed": record.seed, "HV": record.metrics.get("hard_violations"), "soft": record.metrics.get("soft_total")} for record in records],
            use_container_width=True,
            hide_index=True,
        )
        chosen = st.selectbox("Re-open a run", [record.run_id for record in records])
        if st.button("Open selected run"):
            record = next(record for record in records if record.run_id == chosen)
            try:
                problem = state.problem
                if state.dataset_id != record.dataset_id:
                    st.warning("Loading the stored dataset snapshot for this run.")
                if state.dataset is None or record.dataset_fingerprint != dataset_fingerprint(problem_dataset(problem)):
                    snapshot = runs_dir() / "datasets" / record.dataset_fingerprint
                    dataset, report = load_dataset(snapshot)
                    if dataset is None:
                        raise ValueError("the stored dataset snapshot is missing or invalid")
                    base = build_problem(dataset)
                    problem = reweight(base, record.weights)
                    state.dataset = dataset
                    state.report = report
                    state.dataset_id = record.dataset_id
                    state.dataset_fingerprint = record.dataset_fingerprint
                    state.base_problem = base
                    state.problem = problem
                _, solution = load_run(record.run_id, problem, runs_dir())
                state.weights = dict(record.weights)
                state.weights_profile = record.weights_profile
                adopt_solution(state, solution, f"re-opened {record.run_id}", record.run_id)
                st.success("Run re-opened as the current timetable.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not re-open the run: {exc}")
