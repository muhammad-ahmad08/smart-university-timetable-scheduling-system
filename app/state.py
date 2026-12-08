"""Typed Streamlit session state and prerequisite guards.

A page never raises because the user skipped a step: ``require`` renders a
short guidance message and stops the page.  State changes that invalidate
downstream objects are centralised here so no page can forget to clear them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from timetabler.constraints import PROFILES, evaluate, reweight
from timetabler.data import Dataset, ValidationReport
from timetabler.model import Problem, Solution, VerificationReport, verify
from timetabler.repair import VersionStore

from app.config import is_hosted, runs_dir

STATE_KEY = "app"

PAGE_GUIDANCE = {
    "dataset": "Open **1 Data** and load a sample dataset or upload the CSV bundle.",
    "problem": "Open **1 Data** and load a dataset that can be built into a problem.",
    "solution": "Open **2 Solve** and run GA or SA, then adopt a timetable.",
    "versions": "Open **3 View & Export** and adopt a timetable before re-scheduling.",
}


@dataclass
class AppState:
    dataset: Dataset | None = None
    dataset_id: str | None = None
    dataset_fingerprint: str | None = None
    report: ValidationReport | None = None
    override_errors: bool = False
    base_problem: Problem | None = None
    weights_profile: str = "balanced"
    weights: dict[str, float] = field(default_factory=lambda: dict(PROFILES["balanced"]))
    problem: Problem | None = None
    solution: Solution | None = None
    solution_label: str | None = None
    solution_run_id: str | None = None
    verification: VerificationReport | None = None
    versions: VersionStore | None = None
    controller: Any | None = None
    comparison: list[Any] = field(default_factory=list)
    last_repair: Any | None = None
    last_saved_run_id: str | None = None
    hosted: bool = field(default_factory=is_hosted)


def get_state() -> AppState:
    state = st.session_state.get(STATE_KEY)
    if not isinstance(state, AppState):
        state = AppState()
        st.session_state[STATE_KEY] = state
    return state


def reset_state() -> AppState:
    state = AppState()
    st.session_state[STATE_KEY] = state
    return state


def set_dataset(state: AppState, dataset: Dataset, report: ValidationReport, dataset_id: str, fingerprint: str) -> None:
    """Replace the dataset and clear every downstream object."""

    state.dataset = dataset
    state.report = report
    state.dataset_id = dataset_id
    state.dataset_fingerprint = fingerprint
    state.override_errors = False
    state.base_problem = None
    state.problem = None
    state.solution = None
    state.solution_label = None
    state.solution_run_id = None
    state.verification = None
    state.versions = None
    state.controller = None
    state.comparison = []
    state.last_repair = None
    state.last_saved_run_id = None


def clear_dataset(state: AppState, report: ValidationReport | None = None, dataset_id: str = "upload") -> None:
    """Clear the active dataset and all derived objects after a failed load."""

    state.dataset = None
    state.dataset_id = dataset_id
    state.dataset_fingerprint = None
    state.report = report
    state.override_errors = False
    state.base_problem = None
    state.problem = None
    state.solution = None
    state.solution_label = None
    state.solution_run_id = None
    state.verification = None
    state.versions = None
    state.controller = None
    state.comparison = []
    state.last_repair = None
    state.last_saved_run_id = None


def set_problem(state: AppState, problem: Problem) -> None:
    state.base_problem = problem
    state.weights = dict(problem.config.weights)
    state.weights_profile = "balanced"
    state.problem = reweight(problem, state.weights)


def apply_weights(state: AppState, profile: str, weights: dict[str, float]) -> Problem:
    if state.base_problem is None:
        raise ValueError("no base problem is loaded")
    state.weights_profile = profile
    state.weights = dict(weights)
    state.problem = reweight(state.base_problem, state.weights)
    return state.problem


def adopt_solution(state: AppState, solution: Solution, label: str, run_id: str | None = None) -> None:
    if state.problem is None:
        raise ValueError("no problem is loaded")
    state.solution = solution.clone()
    state.solution_label = label
    state.solution_run_id = run_id
    state.verification = verify(state.problem, state.solution)
    state.versions = VersionStore(state.problem, state.solution, label="v0 adopted timetable")
    state.last_repair = None


def refresh_verification(state: AppState) -> None:
    if state.problem is not None and state.solution is not None:
        state.verification = verify(state.problem, state.solution)
    else:
        state.verification = None


def require(state: AppState, *needs: str) -> None:
    """Stop the page with guidance when a prerequisite is missing."""

    for need in needs:
        if need == "dataset" and state.dataset is None:
            _stop("dataset")
        if need == "problem" and state.problem is None:
            _stop("problem")
        if need == "solution" and state.solution is None:
            _stop("solution")
        if need == "versions" and state.versions is None:
            _stop("versions")
        if need == "base_problem" and state.base_problem is None:
            _stop("problem")


def _stop(need: str) -> None:
    st.info(PAGE_GUIDANCE.get(need, "This page needs more setup."))
    st.stop()


def cost_summary(state: AppState) -> Any | None:
    if state.problem is None or state.solution is None:
        return None
    return evaluate(state.problem, state.solution)


def current_runs_dir():
    return runs_dir()
