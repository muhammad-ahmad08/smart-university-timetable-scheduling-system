"""Spec 4 SA tests: schedules, calibration, move selection, driver and schema."""

from __future__ import annotations

import json
from collections import Counter
from math import exp

import numpy as np
import pytest

import timetabler.solvers.sa as sa_module
from timetabler.constraints import DeltaResult, conflict_events, evaluate, sample_legal_move
from timetabler.model import Move, random_solution, verify
from timetabler.solvers.common import EvalCounter, ProgressEvent, SolveResult
from timetabler.solvers.constructive import constructive_solution
from timetabler.solvers.ga import solve as ga_solve
from timetabler.solvers.sa import DEFAULT_PARAMS, resolve_params, solve, solve_from
from timetabler.solvers.sa_moves import MOVE_KINDS, MoveSelector
from timetabler.solvers.sa_schedule import (
    BudgetSchedule,
    GeometricSchedule,
    calibrate_t0,
)

MOVABLE_KINDS = ("relocate", "swap", "room", "day", "lab_swap")


# ---------------------------------------------------------------------------
# §3 additive sampler filter
# ---------------------------------------------------------------------------


def test_sample_legal_move_allowed_never_touches_locked_events(base_problem):
    """The ``allowed`` filter must cover the sampled event and swap partners."""

    solution = random_solution(base_problem, 1234)
    n_events = len(base_problem.events)
    choice = np.random.default_rng(7)
    allowed = frozenset(
        int(index) for index in choice.choice(np.arange(n_events), size=n_events // 2, replace=False)
    )
    mover = np.random.default_rng(99)
    sampled = 0
    for _ in range(500):
        for kind in MOVABLE_KINDS:
            move = sample_legal_move(
                base_problem, solution, mover, kind, attempts=40, allowed=allowed
            )
            if move is None:
                continue
            sampled += 1
            assert base_problem.event_index[move.event_id] in allowed
            if move.other_event_id is not None:
                assert base_problem.event_index[move.other_event_id] in allowed
    assert sampled > 1000, "the filter must not reject nearly every proposal"


def test_sample_legal_move_allowed_none_is_unfiltered_and_stream_stable(base_problem):
    """Omitting ``allowed`` must keep the original draws and event coverage."""

    solution = random_solution(base_problem, 321)
    first_half = frozenset(range(len(base_problem.events) // 2))
    default_rng = np.random.default_rng(5)
    explicit_none_rng = np.random.default_rng(5)
    for _ in range(200):
        default_move = sample_legal_move(
            base_problem, solution, default_rng, "relocate", attempts=40
        )
        explicit_move = sample_legal_move(
            base_problem, solution, explicit_none_rng, "relocate", attempts=40, allowed=None
        )
        assert default_move == explicit_move

    probe = np.random.default_rng(11)
    touched = set()
    for _ in range(500):
        move = sample_legal_move(base_problem, solution, probe, "relocate", attempts=40)
        if move is not None:
            touched.add(base_problem.event_index[move.event_id])
    assert touched - first_half, "allowed=None must not restrict event choice"


def test_sample_legal_move_rejects_explicit_locked_event(base_problem):
    """An explicitly requested but locked event yields no move instead of resampling."""

    solution = random_solution(base_problem, 0)
    allowed = frozenset({0, 1, 2})
    rng = np.random.default_rng(0)
    assert (
        sample_legal_move(
            base_problem, solution, rng, "relocate", event_idx=10, allowed=allowed
        )
        is None
    )
    assert (
        sample_legal_move(base_problem, solution, rng, "swap", event_idx=10, allowed=allowed)
        is None
    )


# ---------------------------------------------------------------------------
# §11.1 Parameters
# ---------------------------------------------------------------------------


def test_resolve_params_defaults_and_validation():
    assert resolve_params(None) == DEFAULT_PARAMS
    assert set(resolve_params(None)) == {
        "cooling",
        "alpha",
        "t0",
        "t0_accept",
        "calibration_moves",
        "t_min_ratio",
        "t_min",
        "moves_per_temp_factor",
        "move_mix",
        "conflict_bias_q",
        "reheat_patience",
        "reheat_beta",
        "max_reheats",
        "reheat_until",
        "stagnation_steps",
        "stagnation_min_progress",
        "max_evaluations",
        "max_iterations",
        "time_budget_s",
        "constructive_rcl",
        "order_noise",
        "proposal_attempts",
        "callback_every",
    }

    with pytest.raises(ValueError, match="alhpa"):
        resolve_params({"alhpa": 0.9})
    bad_values = [
        {"alpha": 1.0},
        {"alpha": 0.0},
        {"conflict_bias_q": 1.1},
        {"move_mix": {kind: 0.0 for kind in MOVE_KINDS}},
        {"t0": 1.0, "t_min": 2.0},
        {"calibration_moves": 49},
        {"reheat_beta": 0.0},
        {"max_reheats": -1},
        {"stagnation_min_progress": 1.5},
        {"max_evaluations": None, "max_iterations": None, "time_budget_s": None},
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            resolve_params(bad)

    geometric = resolve_params(
        {"cooling": "geometric", "max_evaluations": None, "max_iterations": None, "time_budget_s": None}
    )
    assert geometric["cooling"] == "geometric"


def test_supplied_t0_skips_calibration(tiny_problem):
    result = solve(tiny_problem, {"t0": 1.0, "max_evaluations": 300}, seed=0)
    assert result.extra["calibration"] == {"given": True}
    assert result.full_evaluations == 1
    assert result.delta_evaluations == result.evaluations - 1
    assert result.params["t0"] == 1.0


# ---------------------------------------------------------------------------
# §11.2 Schedules (pure)
# ---------------------------------------------------------------------------


def test_geometric_schedule_matches_prd():
    schedule = GeometricSchedule(10.0, 0.01, 0.9)
    assert schedule.next_temperature(10.0) == pytest.approx(9.0)
    temperature = 10.0
    for step in range(20):
        temperature = schedule.next_temperature(temperature)
        assert temperature == pytest.approx(10.0 * 0.9 ** (step + 1))
    assert not schedule.floor_reached(0.01)
    assert schedule.floor_reached(0.0099)
    with pytest.raises(ValueError):
        GeometricSchedule(1.0, 2.0, 0.9)
    with pytest.raises(ValueError):
        GeometricSchedule(2.0, 1.0, 1.0)


def test_budget_schedule_cools_to_floor():
    schedule = BudgetSchedule(10.0, 0.01)
    temperatures = [schedule.temperature(index / 200.0) for index in range(201)]
    assert temperatures[0] == pytest.approx(10.0)
    assert temperatures[-1] == pytest.approx(0.01)
    assert all(right < left for left, right in zip(temperatures, temperatures[1:]))


def test_budget_schedule_reheat_rebases_and_still_ends_at_floor():
    schedule = BudgetSchedule(10.0, 0.01)
    schedule.reheat(0.4, 3.0)
    assert schedule.temperature(0.4) == pytest.approx(3.0)
    assert schedule.temperature(0.6) < 3.0
    assert schedule.temperature(1.0) == pytest.approx(0.01)

    schedule.reheat(0.6, 2.0)
    assert schedule.temperature(0.6) == pytest.approx(2.0)
    assert schedule.temperature(1.0) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        schedule.reheat(0.7, 0.005)


# ---------------------------------------------------------------------------
# §11.3 Calibration
# ---------------------------------------------------------------------------


def _dummy_move(problem) -> Move:
    event = problem.events[0]
    start, room = problem.domains[event.event_id][0]
    return Move("relocate", event.event_id, start, room)


def test_calibration_excludes_hard_increasing_moves(tiny_problem, monkeypatch):
    solution = constructive_solution(tiny_problem, 1)
    deltas = [(0.5, 0)] * 25 + [(1000.0, 1)] * 5
    results = [DeltaResult(True, total, d_hv, total, d_hv) for total, d_hv in deltas]
    monkeypatch.setattr(
        "timetabler.solvers.sa_schedule.delta_total",
        lambda problem, state, move: results.pop(0),
    )
    counter = EvalCounter()
    calibration = calibrate_t0(
        tiny_problem,
        solution,
        np.random.default_rng(0),
        counter,
        n_moves=len(deltas),
        target_accept=0.8,
        move_sampler=lambda rng: _dummy_move(tiny_problem),
    )
    assert calibration.n_worsening_used == 25
    assert calibration.mean_worsening_delta == pytest.approx(0.5)
    assert calibration.achieved_accept == pytest.approx(0.8, abs=1e-3)
    assert calibration.t0 == pytest.approx(-0.5 / np.log(0.8), rel=1e-4)
    assert calibration.fallback is False
    assert counter.delta == len(deltas)


def test_calibration_falls_back_when_soft_samples_are_scarce(tiny_problem, monkeypatch):
    solution = constructive_solution(tiny_problem, 1)
    deltas = [(1.0, 0)] * 10 + [(100.0, 1)] * 10
    results = [DeltaResult(True, total, d_hv, total, d_hv) for total, d_hv in deltas]
    monkeypatch.setattr(
        "timetabler.solvers.sa_schedule.delta_total",
        lambda problem, state, move: results.pop(0),
    )
    counter = EvalCounter()
    calibration = calibrate_t0(
        tiny_problem,
        solution,
        np.random.default_rng(0),
        counter,
        n_moves=len(deltas),
        target_accept=0.8,
        move_sampler=lambda rng: _dummy_move(tiny_problem),
    )
    # Fewer than 20 soft-worsening moves: the widened set also keeps the low
    # hard-increasing deltas below W_H / 2.
    assert calibration.n_worsening_used == 20
    assert calibration.mean_worsening_delta == pytest.approx(50.5)
    assert calibration.achieved_accept == pytest.approx(0.8, abs=1e-3)
    assert counter.delta == len(deltas)


def test_calibration_falls_back_when_nothing_worsens(tiny_problem, monkeypatch):
    solution = constructive_solution(tiny_problem, 1)
    results = [DeltaResult(True, -1.0, 0, 0.0, 0) for _ in range(30)]
    monkeypatch.setattr(
        "timetabler.solvers.sa_schedule.delta_total",
        lambda problem, state, move: results.pop(0),
    )
    counter = EvalCounter()
    calibration = calibrate_t0(
        tiny_problem,
        solution,
        np.random.default_rng(0),
        counter,
        n_moves=30,
        target_accept=0.8,
        move_sampler=lambda rng: _dummy_move(tiny_problem),
    )
    assert calibration.fallback is True
    assert calibration.t0 == pytest.approx(0.05)
    assert calibration.n_worsening_used == 0
    assert counter.delta == 30


def test_calibration_on_base_is_reproducible(base_problem):
    solution = constructive_solution(base_problem, 0)
    selector = MoveSelector(base_problem, DEFAULT_PARAMS["move_mix"], 0.5, 20)

    def run(seed):
        counter = EvalCounter()
        return (
            calibrate_t0(
                base_problem,
                solution,
                np.random.default_rng(seed),
                counter,
                n_moves=300,
                target_accept=0.8,
                move_sampler=lambda rng: selector.propose(
                    base_problem, solution, conflict_events(base_problem, solution), rng
                ),
            ),
            counter,
        )

    first, first_counter = run(3)
    second, second_counter = run(3)
    assert first.t0 == second.t0
    assert first.achieved_accept == pytest.approx(0.8, abs=1e-3)
    assert first_counter.delta == first.n_sampled
    assert second_counter.delta == second.n_sampled


# ---------------------------------------------------------------------------
# §11.4 Metropolis
# ---------------------------------------------------------------------------


class _CountingRng:
    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.draws = 0

    def random(self) -> float:
        self.draws += 1
        return float(self._rng.random())


def test_metropolis_acceptance_probability_and_stream_usage():
    rng = _CountingRng(0)
    assert sa_module._metropolis_accept(-5.0, 1.0, rng) is True
    assert sa_module._metropolis_accept(0.0, 1.0, rng) is True
    assert rng.draws == 0, "non-worsening moves must not consume the accept stream"

    trials = 20000
    accepted = sum(sa_module._metropolis_accept(1.0, 1.0, rng) for _ in range(trials))
    assert rng.draws == trials
    assert accepted / trials == pytest.approx(exp(-1.0), abs=0.02)
    assert sa_module._metropolis_accept(1.0, 0.0, rng) is False


# ---------------------------------------------------------------------------
# §11.5 Move selection
# ---------------------------------------------------------------------------


def test_move_mix_distribution_and_zero_weights(tiny_problem):
    mix = {"relocate": 0.40, "swap": 0.25, "room": 0.15, "day": 0.10, "lab_swap": 0.10}
    selector = MoveSelector(tiny_problem, mix, 0.5, 20)
    rng = np.random.default_rng(0)
    draws = 20000
    counts = Counter(selector.pick_kind(rng) for _ in range(draws))
    for kind, weight in mix.items():
        assert counts[kind] / draws == pytest.approx(weight, abs=0.02)

    zero_selector = MoveSelector(
        tiny_problem, {"relocate": 0.0, "swap": 1.0, "room": 0.0, "day": 0.0, "lab_swap": 0.0}, 0.5, 20
    )
    assert {zero_selector.pick_kind(rng) for _ in range(1000)} == {"swap"}


def test_conflict_bias_picks_from_the_conflict_set(base_problem):
    solution = constructive_solution(base_problem, 0)
    conflicts = conflict_events(base_problem, solution)
    assert conflicts, "the constructive start should contain clashes"

    biased = MoveSelector(base_problem, DEFAULT_PARAMS["move_mix"], 1.0, 20)
    rng = np.random.default_rng(1)
    seen = 0
    for _ in range(500):
        move = biased.propose(base_problem, solution, conflicts, rng)
        if move is None:
            continue
        seen += 1
        assert base_problem.event_index[move.event_id] in set(conflicts)
    assert seen > 100

    uniform = MoveSelector(base_problem, DEFAULT_PARAMS["move_mix"], 0.0, 20)
    touched = set()
    for _ in range(500):
        move = uniform.propose(base_problem, solution, conflicts, rng)
        if move is not None:
            touched.add(base_problem.event_index[move.event_id])
    assert touched - set(conflicts)

    empty = MoveSelector(base_problem, DEFAULT_PARAMS["move_mix"], 1.0, 20)
    assert empty.propose(base_problem, solution, [], rng) is not None


def test_lab_swap_falls_back_to_relocate_on_theory_events(tiny_problem):
    theory = frozenset(
        index for index, event in enumerate(tiny_problem.events) if event.course_type == "lecture"
    )
    selector = MoveSelector(
        tiny_problem,
        {"relocate": 0.0, "swap": 0.0, "room": 0.0, "day": 0.0, "lab_swap": 1.0},
        0.0,
        20,
        movable=theory,
    )
    solution = constructive_solution(tiny_problem, 0)
    move = selector.propose(tiny_problem, solution, [], np.random.default_rng(0))
    assert move is not None
    assert move.kind == "relocate"


def test_debug_conflict_cache_never_goes_stale(tiny_problem):
    result = solve_from(
        tiny_problem, {"max_evaluations": 800}, seed=1, _debug_check_conflicts=True
    )
    assert result.evaluations == 800
    assert result.extra["move_stats"]["proposal_failed"] >= 0


# ---------------------------------------------------------------------------
# §11.6 Incremental consistency
# ---------------------------------------------------------------------------


def test_incremental_cost_matches_full_evaluate(tiny_problem):
    result = solve_from(
        tiny_problem, {"max_evaluations": 1500}, seed=2, _debug_check_conflicts=True
    )
    fresh = evaluate(tiny_problem, result.best_solution)
    assert fresh.hard_violations == result.best_cost.hard_violations
    assert fresh.total == pytest.approx(result.best_cost.total, abs=1e-9)


# ---------------------------------------------------------------------------
# §11.7 Determinism
# ---------------------------------------------------------------------------


def _without_timing(extra: dict) -> dict:
    return {key: value for key, value in extra.items() if key not in {"timing", "eval_time_ms"}}


def test_sa_is_deterministic_for_the_same_seed(tiny_problem):
    first = solve(tiny_problem, {"max_evaluations": 1500}, seed=4)
    second = solve(tiny_problem, {"max_evaluations": 1500}, seed=4)
    assert first.best_solution.placements == second.best_solution.placements
    assert first.evaluations == second.evaluations
    first_history = [{k: v for k, v in row.items() if k != "elapsed_s"} for row in first.history]
    second_history = [{k: v for k, v in row.items() if k != "elapsed_s"} for row in second.history]
    assert first_history == second_history
    assert _without_timing(first.extra) == _without_timing(second.extra)

    different = solve(tiny_problem, {"max_evaluations": 1500}, seed=5)
    assert (
        different.best_solution.placements != first.best_solution.placements
        or different.history != first.history
    )


def test_time_driven_runs_are_flagged_non_deterministic(tiny_problem):
    driven = solve(tiny_problem, {"max_evaluations": None, "time_budget_s": 0.3}, seed=0)
    assert driven.stop_reason == "time_budget"
    assert driven.deterministic is False

    safety_cap = solve(tiny_problem, {"max_evaluations": 500, "time_budget_s": 30.0}, seed=0)
    assert safety_cap.stop_reason == "max_evaluations"
    assert safety_cap.deterministic is True


# ---------------------------------------------------------------------------
# §11.8 Stop reasons
# ---------------------------------------------------------------------------


def test_max_evaluations_is_exact_and_calibration_is_clamped(tiny_problem):
    clamped = solve(tiny_problem, {"max_evaluations": 100}, seed=0)
    assert clamped.stop_reason == "max_evaluations"
    assert clamped.evaluations == 100
    assert clamped.extra["calibration"]["clamped"] is True
    assert clamped.extra["calibration"]["clamped_moves"] == 99

    smallest = solve(tiny_problem, {"max_evaluations": 1}, seed=0)
    assert smallest.stop_reason == "max_evaluations"
    assert smallest.evaluations == 1
    assert smallest.extra["calibration"]["clamped_moves"] == 0
    assert smallest.extra["calibration"]["fallback"] is True


def test_max_iterations_is_exact(tiny_problem):
    result = solve(tiny_problem, {"max_evaluations": None, "max_iterations": 50}, seed=0)
    assert result.stop_reason == "max_iterations"
    assert result.history[-1]["iteration"] == 50
    assert result.delta_evaluations == result.extra["calibration"]["n_sampled"] + 50


def test_temperature_floor_stops_geometric_runs(tiny_problem):
    result = solve(
        tiny_problem,
        {
            "cooling": "geometric",
            "t0": 1.0,
            "t_min": 0.01,
            "alpha": 0.5,
            "max_evaluations": None,
        },
        seed=0,
    )
    assert result.stop_reason == "temperature_floor"
    assert result.extra["schedule"]["final_temperature"] < 0.01


def test_stagnation_stops_converged_runs(tiny_problem):
    result = solve(
        tiny_problem,
        {
            "max_evaluations": None,
            "max_iterations": 6000,
            "stagnation_steps": 3,
            "stagnation_min_progress": 0.0,
            "max_reheats": 0,
        },
        seed=0,
    )
    assert result.stop_reason == "stagnation"
    assert result.extra["schedule"]["reheats"] == 0


def test_stagnation_does_not_fire_before_min_progress(tiny_problem):
    def callback(event: ProgressEvent) -> bool | None:
        return False if event.extra["progress"] >= 0.5 else None

    result = solve(
        tiny_problem,
        {
            "max_evaluations": 2000,
            "stagnation_steps": 1,
            "stagnation_min_progress": 0.9,
            "max_reheats": 0,
            "callback_every": 50,
        },
        seed=0,
        callback=callback,
    )
    assert result.stop_reason == "callback_stop"


def test_stagnation_waits_while_reheats_remain(tiny_problem):
    result = solve(
        tiny_problem,
        {
            "max_evaluations": 2000,
            "stagnation_steps": 1,
            "stagnation_min_progress": 0.0,
            "max_reheats": 5,
            "reheat_patience": 100000,
        },
        seed=0,
    )
    assert result.stop_reason == "max_evaluations"
    assert result.extra["schedule"]["reheats"] == 0


def test_callback_stop_none_continues_and_exceptions_propagate(tiny_problem):
    events: list[ProgressEvent] = []

    def stopping(event: ProgressEvent) -> bool | None:
        events.append(event)
        return None if event.step < 300 else False

    result = solve(
        tiny_problem,
        {"max_evaluations": 2000, "callback_every": 100},
        seed=0,
        callback=stopping,
    )
    assert result.stop_reason == "callback_stop"
    assert events and events[-1].algorithm == "sa"

    with pytest.raises(RuntimeError, match="boom"):
        solve(
            tiny_problem,
            {"max_evaluations": 500},
            seed=0,
            callback=lambda event: (_ for _ in ()).throw(RuntimeError("boom")),
        )


# ---------------------------------------------------------------------------
# §11.9 Reheating and schedule end-to-end
# ---------------------------------------------------------------------------


def test_reheating_raises_temperature_and_respects_cap(tiny_problem):
    params = {
        "max_evaluations": 4000,
        "reheat_patience": 1,
        "reheat_until": 1.0,
        "stagnation_steps": None,
        "max_reheats": 2,
    }
    result = solve(tiny_problem, params, seed=0)
    schedule = result.extra["schedule"]
    assert schedule["reheats"] <= 2
    assert schedule["reheats"] >= 1
    reheat_target = result.params["reheat_beta"] * schedule["t0"]
    temperatures = [row["temperature"] for row in result.history]
    assert any(
        temperature == pytest.approx(reheat_target, rel=1e-6) for temperature in temperatures
    )
    assert temperatures[-1] < reheat_target
    assert schedule["final_temperature"] == pytest.approx(schedule["t_min"], rel=1e-9)

    off = solve(tiny_problem, {**params, "max_evaluations": 2000, "max_reheats": 0}, seed=0)
    assert off.extra["schedule"]["reheats"] == 0


@pytest.mark.parametrize("max_reheats", [0, 2])
def test_budget_schedule_ends_at_t_min_when_evaluations_run_out(tiny_problem, max_reheats):
    result = solve(
        tiny_problem,
        {
            "max_evaluations": 2000,
            "max_reheats": max_reheats,
            "reheat_patience": 1,
            "reheat_until": 1.0,
            "stagnation_steps": None,
        },
        seed=0,
    )
    assert result.stop_reason == "max_evaluations"
    schedule = result.extra["schedule"]
    assert schedule["final_temperature"] == pytest.approx(schedule["t_min"], rel=0.01)


# ---------------------------------------------------------------------------
# §11.10 Result schema parity
# ---------------------------------------------------------------------------


def test_result_schema_parity_with_the_ga(tiny_problem):
    sa_result = solve(tiny_problem, {"max_evaluations": 800}, seed=0)
    ga_result = ga_solve(
        tiny_problem, {"max_evaluations": 200, "generations": 50, "population": 6}, seed=0
    )

    assert type(sa_result) is type(ga_result) is SolveResult
    assert sa_result.algorithm == "sa"
    assert sa_result.evaluations == sa_result.full_evaluations + sa_result.delta_evaluations
    assert sa_result.feasible == sa_result.verification.is_feasible
    assert all(
        right["best_cost"] <= left["best_cost"] + 1e-9
        for left, right in zip(sa_result.history, sa_result.history[1:])
    )
    assert 1 <= len(sa_result.history) <= 2000
    assert sa_result.history[0]["iteration"] == 0
    assert sa_result.history[-1]["iteration"] > 0
    json.dumps(sa_result.params)
    assert "placements" not in sa_result.to_dict()

    events: list[ProgressEvent] = []

    def callback(event: ProgressEvent) -> bool:
        events.append(event)
        return True

    solve(tiny_problem, {"max_evaluations": 200}, seed=0, callback=callback)
    ga_solve(
        tiny_problem,
        {"max_evaluations": 100, "generations": 10, "population": 4},
        seed=0,
        callback=callback,
    )
    assert {event.algorithm for event in events} == {"sa", "ga"}


# ---------------------------------------------------------------------------
# §11.11 Warm start and locked events
# ---------------------------------------------------------------------------


def test_warm_start_and_locked_events(tiny_problem, monkeypatch):
    initial = constructive_solution(tiny_problem, 7)
    initial_breakdown = evaluate(tiny_problem, initial)
    warm = solve_from(
        tiny_problem,
        {"max_evaluations": 500, "t0": 1.0},
        seed=0,
        initial_solution=initial,
    )
    assert warm.extra["init_stats"]["warm_start"] is True
    assert warm.history[0]["current_cost"] == pytest.approx(initial_breakdown.total)

    movable = frozenset(index for index in range(len(tiny_problem.events)) if index % 2 == 0)
    locked = [index for index in range(len(tiny_problem.events)) if index not in movable]
    seen: list[Move] = []
    real_delta_total = sa_module.delta_total

    def spy(problem, solution, move):
        seen.append(move)
        return real_delta_total(problem, solution, move)

    monkeypatch.setattr(sa_module, "delta_total", spy)
    restricted = solve_from(
        tiny_problem,
        {"max_evaluations": 600},
        seed=1,
        initial_solution=initial,
        movable_events=sorted(movable),
    )
    for index in locked:
        assert restricted.best_solution.placements[index] == initial.placements[index]
    assert seen
    for move in seen:
        assert tiny_problem.event_index[move.event_id] in movable
        if move.other_event_id is not None:
            assert tiny_problem.event_index[move.other_event_id] in movable


# ---------------------------------------------------------------------------
# §11.13 Tiny end-to-end
# ---------------------------------------------------------------------------


def test_tiny_dataset_end_to_end(tiny_problem):
    result = solve(tiny_problem, {"max_evaluations": 3000}, seed=0)
    assert result.feasible is True
    assert result.best_cost.hard_violations == 0
    assert verify(tiny_problem, result.best_solution).is_feasible is True


# ---------------------------------------------------------------------------
# §11.14 Base integration (slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_base_run_is_verified_and_reports(base_problem):
    result = solve(base_problem, {}, seed=0)
    assert result.stop_reason in {"max_evaluations", "time_budget"}
    assert result.best_cost.hard_violations == result.verification.hard_violations
    assert result.feasible == result.verification.is_feasible
    assert result.evaluations == result.full_evaluations + result.delta_evaluations
    iterations_per_second = result.evaluations / max(result.runtime_s, 1e-9)
    print(
        f"\nSA base: stop={result.stop_reason} evals={result.evaluations} "
        f"hv={result.best_cost.hard_violations} cost={result.best_cost.total:.4f} "
        f"evals/s={iterations_per_second:.1f} T0={result.extra['schedule']['t0']:.4f} "
        f"reheats={result.extra['schedule']['reheats']}"
    )
    assert result.extra["schedule"]["t0"] > 0.0
    assert len(result.history) <= 2000
