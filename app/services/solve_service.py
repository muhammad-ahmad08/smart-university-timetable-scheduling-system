"""Solve-page service: solver parameter forms and background run control.

The worker thread never touches Streamlit state.  It appends progress events to
a lock-protected buffer; the page polls that buffer.  This is what makes the
Stop button return the best-so-far result instead of killing the script.
"""

from __future__ import annotations

import threading
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Any, Literal

import pandas as pd

from timetabler.solvers import (
    DEFAULT_PARAMS as GA_DEFAULT_PARAMS,
    ProgressEvent,
    SA_DEFAULT_PARAMS,
    SolveResult,
    resolve_params as ga_resolve_params,
    sa_resolve_params,
    solve,
    solve_sa,
)

from app.config import HOSTED_EVALUATION_CAP, HOSTED_TIME_CAP_S

MAX_EVENTS = 5000


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    kind: Literal["int", "float", "choice", "bool", "optional_float", "dict"]
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple | None = None
    help: str = ""
    advanced: bool = False


def _int(key, label, minimum, maximum, help="", advanced=False) -> ParamSpec:
    return ParamSpec(key, label, "int", minimum, maximum, 1, None, help, advanced)


def _float(key, label, minimum, maximum, step=0.01, help="", advanced=False) -> ParamSpec:
    return ParamSpec(key, label, "float", minimum, maximum, step, None, help, advanced)


PARAM_SPECS: dict[str, list[ParamSpec]] = {
    "ga": [
        _int("population", "Population", 4, 500, "Number of individuals."),
        _int("generations", "Generations", 1, 100_000, "Upper generation limit."),
        _float("p_c", "Crossover probability", 0.0, 1.0, 0.01),
        _float("p_m", "Mutation probability", 0.0, 1.0, 0.001),
        _float("elite_frac", "Elite fraction", 0.0, 0.5, 0.01),
        ParamSpec("selection", "Selection", "choice", choices=("tournament", "roulette")),
        _int("tournament_k", "Tournament size", 2, 20, advanced=True),
        _float("crossover_mix", "Section-block crossover mix", 0.0, 1.0, 0.05, advanced=True),
        ParamSpec("mutation_mix", "Mutation mix", "dict", help="Weights for relocate/room/day/swap/lab_swap.", advanced=True),
        ParamSpec("adaptive_mutation", "Adaptive mutation", "bool", advanced=True),
        _float("diversity_threshold", "Diversity threshold", 0.0, 1.0, 0.01, advanced=True),
        _int("repair_steps", "Repair steps", 0, 500, advanced=True),
        _float("repair_fraction", "Repair fraction", 0.0, 1.0, 0.05),
        _float("constructive_fraction", "Constructive fraction", 0.0, 1.0, 0.05, advanced=True),
        _int("constructive_rcl", "Constructive RCL", 1, 20, advanced=True),
        ParamSpec("time_budget_s", "Time budget (s)", "optional_float", 0.01, 86_400, 1.0, advanced=True),
        ParamSpec("max_evaluations", "Max evaluations", "int", 1, 10_000_000, 1, advanced=True),
        _int("stagnation_generations", "Stagnation generations", 1, 100_000, advanced=True),
        _int("callback_every", "Callback every", 1, 1000, advanced=True),
    ],
    "sa": [
        ParamSpec("cooling", "Cooling schedule", "choice", choices=("budget", "geometric")),
        _float("alpha", "Geometric alpha", 0.0, 1.0, 0.0005, advanced=True),
        ParamSpec("t0", "Initial temperature", "optional_float", 0.0, 1_000_000, 1.0, advanced=True),
        _float("t0_accept", "Initial acceptance target", 0.01, 0.99, 0.01, advanced=True),
        _int("calibration_moves", "Calibration moves", 10, 100_000, advanced=True),
        _float("t_min_ratio", "Minimum temperature ratio", 0.0, 1.0, 0.0001, advanced=True),
        ParamSpec("t_min", "Minimum temperature", "optional_float", 0.0, 1_000_000, 0.001, advanced=True),
        _float("moves_per_temp_factor", "Moves per temperature", 0.01, 100.0, 0.1, advanced=True),
        ParamSpec("move_mix", "Move mix", "dict", help="Weights for relocate/swap/room/day/lab_swap.", advanced=True),
        _float("conflict_bias_q", "Conflict bias", 0.0, 1.0, 0.05),
        _int("reheat_patience", "Reheat patience", 1, 100_000, advanced=True),
        _float("reheat_beta", "Reheat beta", 0.0, 1.0, 0.05, advanced=True),
        _int("max_reheats", "Max reheats", 0, 50),
        _float("reheat_until", "Reheat until", 0.0, 1.0, 0.05, advanced=True),
        ParamSpec("stagnation_steps", "Stagnation steps", "int", 1, 100_000, 1, advanced=True),
        _float("stagnation_min_progress", "Stagnation progress", 0.0, 1.0, 0.05, advanced=True),
        ParamSpec("max_evaluations", "Max evaluations", "int", 1, 10_000_000, 1),
        ParamSpec("max_iterations", "Max iterations", "int", 1, 10_000_000, 1, advanced=True),
        ParamSpec("time_budget_s", "Time budget (s)", "optional_float", 0.01, 86_400, 1.0),
        _int("constructive_rcl", "Constructive RCL", 1, 20, advanced=True),
        _float("order_noise", "Order noise", 0.0, 10.0, 0.01, advanced=True),
        _int("proposal_attempts", "Proposal attempts", 1, 1000, advanced=True),
        _int("callback_every", "Callback every", 1, 10_000, advanced=True),
    ],
}

HIDDEN_PARAMS: dict[str, set[str]] = {"ga": set(), "sa": set()}


def default_params(algorithm: str) -> dict[str, Any]:
    """Return a deep copy of the solver's authoritative defaults."""

    source = GA_DEFAULT_PARAMS if algorithm == "ga" else SA_DEFAULT_PARAMS
    return deepcopy(dict(source))


def build_params(algorithm: str, form_values: dict[str, Any], hosted: bool = False) -> dict[str, Any]:
    """Merge form values, apply budget mode and validate through the solver."""

    if algorithm not in {"ga", "sa"}:
        raise ValueError("algorithm must be 'ga' or 'sa'")
    params = default_params(algorithm)
    for key, value in form_values.items():
        if key in {"budget_mode", "budget_value", "seed"}:
            continue
        if key in params:
            params[key] = deepcopy(value)
    mode = form_values.get("budget_mode")
    value = form_values.get("budget_value")
    if mode in {"wall", "evaluations"} and value is not None:
        if mode == "wall":
            budget = float(value)
            if hosted:
                budget = min(budget, HOSTED_TIME_CAP_S)
            params["time_budget_s"] = budget
            params["max_evaluations"] = None
            if "max_iterations" in params:
                params["max_iterations"] = None
        else:
            budget = int(value)
            if hosted:
                budget = min(budget, HOSTED_EVALUATION_CAP)
            params["max_evaluations"] = budget
            params["time_budget_s"] = None
            if "max_iterations" in params:
                params["max_iterations"] = None
    if hosted and params.get("time_budget_s") is not None:
        params["time_budget_s"] = min(float(params["time_budget_s"]), HOSTED_TIME_CAP_S)
    if hosted and params.get("max_evaluations") is not None:
        params["max_evaluations"] = min(int(params["max_evaluations"]), HOSTED_EVALUATION_CAP)
    resolver = ga_resolve_params if algorithm == "ga" else sa_resolve_params
    return resolver(params)


class RunStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    FINISHED = "FINISHED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class RunRequest:
    algorithm: Literal["ga", "sa"]
    params: dict
    seed: int
    weights_profile: str
    label: str


class RunController:
    """Run one solver in a background thread and expose a polled event buffer."""

    def __init__(self, problem, request: RunRequest, *, sync: bool = False):
        self.problem = problem
        self.request = request
        self.sync = sync
        self.status = RunStatus.IDLE
        self.result: SolveResult | None = None
        self.error: str | None = None
        self._events: list[ProgressEvent] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._elapsed = 0.0

    def start(self) -> None:
        """Start the worker once; synchronous mode is reserved for tests."""
        if self.status in {RunStatus.RUNNING, RunStatus.STOPPING}:
            return
        self.status = RunStatus.RUNNING
        self._started = perf_counter()
        self.error = None
        if self.sync:
            self._run()
        else:
            self._thread = threading.Thread(target=self._run, name=f"timetabler-{self.request.algorithm}", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Request cooperative cancellation at the solver's next callback."""
        self._stop.set()
        if self.status == RunStatus.RUNNING:
            self.status = RunStatus.STOPPING

    def _callback(self, event: ProgressEvent) -> bool:
        with self._lock:
            self._events.append(event)
            if len(self._events) > MAX_EVENTS:
                # Drop every second old event, keeping the newest half and every recent point.
                self._events = self._events[::2] if len(self._events) % 2 else self._events[1::2]
        return not self._stop.is_set()

    def _run(self) -> None:
        try:
            solver = solve if self.request.algorithm == "ga" else solve_sa
            self.result = solver(
                self.problem,
                self.request.params,
                self.request.seed,
                callback=self._callback,
            )
            self.status = RunStatus.FINISHED
        except Exception as exc:  # noqa: BLE001 - the UI must show the message
            self.error = f"{type(exc).__name__}: {exc}"
            self.status = RunStatus.FAILED
        finally:
            self._elapsed = perf_counter() - self._started

    def events(self) -> list[ProgressEvent]:
        """Return a lock-protected snapshot of sampled progress events."""
        with self._lock:
            return list(self._events)

    def latest(self) -> ProgressEvent | None:
        """Return the newest progress event, if one has been emitted."""
        with self._lock:
            return self._events[-1] if self._events else None

    @property
    def elapsed_s(self) -> float:
        """Return elapsed runtime, including the active run if still running."""
        if self.status in {RunStatus.RUNNING, RunStatus.STOPPING}:
            return perf_counter() - self._started
        return self._elapsed

    def join(self, timeout: float | None = None) -> None:
        """Wait for the worker in tests or a comparison orchestrator."""
        if self._thread is not None:
            self._thread.join(timeout)


class RunManager:
    """Process-wide gate that allows one solver run at a time."""

    def __init__(self, max_concurrent: int = 1):
        self.max_concurrent = max_concurrent
        self._owners: set[str] = set()
        self._lock = threading.Lock()

    def try_acquire(self, owner: str) -> bool:
        """Acquire a process-wide run slot for this session owner."""
        with self._lock:
            if len(self._owners) >= self.max_concurrent:
                return False
            self._owners.add(owner)
            return True

    def release(self, owner: str) -> None:
        """Release the run slot if this owner currently holds it."""
        with self._lock:
            self._owners.discard(owner)


def history_frame(events: list[ProgressEvent]) -> pd.DataFrame:
    """Convert sampled solver events into the live chart's tabular model."""
    rows = []
    for event in events:
        row = {
            "step": event.step,
            "elapsed_s": event.elapsed_s,
            "evaluations": event.evaluations,
            "best_cost": event.best_cost,
            "best_hv": event.best_hv,
            "best_soft": event.best_soft,
            "current_cost": event.current_cost,
        }
        row.update(event.extra)
        rows.append(row)
    return pd.DataFrame(rows)


def run_comparison(problem, ga_params: dict, sa_params: dict, seed: int, weights_profile: str, label: str) -> list[RunController]:
    """Run GA then SA sequentially with the same budget mode (test helper)."""

    controllers = []
    for algorithm, params in (("ga", ga_params), ("sa", sa_params)):
        controller = RunController(
            problem,
            RunRequest(algorithm, params, seed, weights_profile, f"{label}-{algorithm}"),
            sync=True,
        )
        controller.start()
        controllers.append(controller)
    return controllers


class ComparisonController:
    """Run GA then SA on a worker thread while exposing the active controller."""

    def __init__(self, controllers: list[RunController]):
        if len(controllers) != 2:
            raise ValueError("a GA/SA comparison requires exactly two controllers")
        self.controllers = controllers
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._active_index = 0
        self.status = RunStatus.IDLE
        self.error: str | None = None

    @property
    def active(self) -> RunController:
        """Return whichever controller is currently running or most recently ran."""
        return self.controllers[self._active_index]

    @property
    def request(self) -> RunRequest:
        """Expose the active request for the shared progress view."""
        return self.active.request

    @property
    def result(self) -> SolveResult | None:
        """Expose the active run's result to a generic result consumer."""
        return self.active.result

    @property
    def elapsed_s(self) -> float:
        """Sum completed comparison time and the active solver's elapsed time."""
        return sum(controller.elapsed_s for controller in self.controllers[: self._active_index]) + self.active.elapsed_s

    def events(self) -> list[ProgressEvent]:
        """Return progress events for the active algorithm only."""
        return self.active.events()

    def latest(self) -> ProgressEvent | None:
        """Return the newest progress event from the active algorithm."""
        return self.active.latest()

    def start(self) -> None:
        """Run the two solvers sequentially on a worker thread."""
        if self.status != RunStatus.IDLE:
            return
        self.status = RunStatus.RUNNING
        self._thread = threading.Thread(target=self._run, name="timetabler-comparison", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        for index, controller in enumerate(self.controllers):
            self._active_index = index
            if self._stop.is_set():
                self.status = RunStatus.FINISHED
                return
            controller.start()
            controller.join()
            if controller.status == RunStatus.FAILED:
                self.error = controller.error
                self.status = RunStatus.FAILED
                return
            if controller.result is not None and controller.result.stop_reason == "callback_stop":
                self.status = RunStatus.FINISHED
                return
        self.status = RunStatus.FINISHED

    def stop(self) -> None:
        """Stop the active solver and do not launch the queued comparison run."""
        self._stop.set()
        if self.status == RunStatus.RUNNING:
            self.status = RunStatus.STOPPING
        self.active.stop()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the comparison orchestrator in a test or shutdown path."""
        if self._thread is not None:
            self._thread.join(timeout)


__all__ = [
    "HIDDEN_PARAMS",
    "MAX_EVENTS",
    "ComparisonController",
    "PARAM_SPECS",
    "ParamSpec",
    "RunController",
    "RunManager",
    "RunRequest",
    "RunStatus",
    "build_params",
    "default_params",
    "history_frame",
    "run_comparison",
]
