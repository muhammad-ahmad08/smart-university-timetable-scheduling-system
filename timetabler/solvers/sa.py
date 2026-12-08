"""Simulated Annealing driver with the frozen shared solver signature.

SA searches with Spec 2's objective and Spec 3's shared infrastructure only.
The default cooling schedule is budget-driven so a 60 s run actually reaches
``T_min``; the PRD's geometric schedule stays available unchanged for the E5
sweep.  Every proposal is scored with ``delta_total`` and applied in place only
when accepted, so the run never pays for a full evaluation inside the loop.
"""

from __future__ import annotations

from copy import deepcopy
from math import exp, isfinite, log
from time import perf_counter
from typing import Any, Callable, Sequence

import numpy as np

from timetabler.constraints import conflict_events, current_cost, delta_total, evaluate
from timetabler.model import Problem, Solution, apply_move_inplace, verify
from timetabler.solvers.common import (
    Budget,
    EvalCounter,
    PenaltyTerm,
    ProgressEvent,
    SolveResult,
    StopReason,
    build_context,
    history_sample,
    make_streams,
)
from timetabler.solvers.constructive import constructive_solution
from timetabler.solvers.sa_moves import MOVE_KINDS, MoveSelector
from timetabler.solvers.sa_schedule import (
    BudgetSchedule,
    CalibrationResult,
    GeometricSchedule,
    calibrate_t0,
)

DEFAULT_PARAMS: dict[str, Any] = {
    "cooling": "budget",
    "alpha": 0.999,
    "t0": None,
    "t0_accept": 0.8,
    "calibration_moves": 500,
    "t_min_ratio": 1e-3,
    "t_min": None,
    "moves_per_temp_factor": 1.0,
    "move_mix": {"relocate": 0.40, "swap": 0.25, "room": 0.15, "day": 0.10, "lab_swap": 0.10},
    "conflict_bias_q": 0.5,
    "reheat_patience": 40,
    "reheat_beta": 0.3,
    "max_reheats": 2,
    "reheat_until": 0.8,
    "stagnation_steps": 80,
    "stagnation_min_progress": 0.5,
    "max_evaluations": 75000,
    "max_iterations": None,
    "time_budget_s": None,
    "constructive_rcl": 3,
    "order_noise": 0.1,
    "proposal_attempts": 20,
    "callback_every": 500,
}

SA_STREAM_NAMES: tuple[str, ...] = ("init", "moves", "accept", "calibration")


def resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Fill defaults, validate ranges and reject unknown keys.

    As with the GA, a misspelled parameter silently falling back to a default
    would corrupt an entire experiment sweep, so unknown keys are a hard error
    listing every offender.  Budget mode additionally requires at least one
    explicit cap, otherwise the schedule has no progress source.
    """

    supplied = {} if params is None else dict(params)
    unknown = sorted(set(supplied).difference(DEFAULT_PARAMS))
    if unknown:
        raise ValueError(f"unknown SA parameter(s): {', '.join(unknown)}")
    resolved = deepcopy(DEFAULT_PARAMS)
    resolved.update(supplied)

    if resolved["cooling"] not in {"budget", "geometric"}:
        raise ValueError("cooling must be 'budget' or 'geometric'")
    resolved["alpha"] = _as_float(
        "alpha", resolved["alpha"], 0.0, 1.0, open_low=True, open_high=True
    )
    resolved["t0"] = _as_optional_positive_float("t0", resolved["t0"])
    resolved["t0_accept"] = _as_float(
        "t0_accept", resolved["t0_accept"], 0.0, 1.0, open_low=True, open_high=True
    )
    resolved["calibration_moves"] = _as_int("calibration_moves", resolved["calibration_moves"], 50)
    resolved["t_min_ratio"] = _as_float(
        "t_min_ratio", resolved["t_min_ratio"], 0.0, 1.0, open_low=True, open_high=True
    )
    resolved["t_min"] = _as_optional_positive_float("t_min", resolved["t_min"])
    resolved["moves_per_temp_factor"] = _as_float(
        "moves_per_temp_factor", resolved["moves_per_temp_factor"], 0.0, float("inf"), open_low=True
    )
    resolved["move_mix"] = _validate_move_mix(resolved["move_mix"])
    resolved["conflict_bias_q"] = _as_float("conflict_bias_q", resolved["conflict_bias_q"], 0.0, 1.0)
    resolved["reheat_patience"] = _as_int("reheat_patience", resolved["reheat_patience"], 1)
    resolved["reheat_beta"] = _as_float("reheat_beta", resolved["reheat_beta"], 0.0, 1.0, open_low=True)
    resolved["max_reheats"] = _as_int("max_reheats", resolved["max_reheats"], 0)
    resolved["reheat_until"] = _as_float("reheat_until", resolved["reheat_until"], 0.0, 1.0)
    resolved["stagnation_steps"] = _as_optional_int("stagnation_steps", resolved["stagnation_steps"], 1)
    resolved["stagnation_min_progress"] = _as_float(
        "stagnation_min_progress", resolved["stagnation_min_progress"], 0.0, 1.0
    )
    resolved["max_evaluations"] = _as_optional_int("max_evaluations", resolved["max_evaluations"], 1)
    resolved["max_iterations"] = _as_optional_int("max_iterations", resolved["max_iterations"], 1)
    resolved["time_budget_s"] = _as_optional_positive_float("time_budget_s", resolved["time_budget_s"])
    resolved["constructive_rcl"] = _as_int("constructive_rcl", resolved["constructive_rcl"], 1)
    resolved["order_noise"] = _as_float("order_noise", resolved["order_noise"], 0.0, float("inf"))
    resolved["proposal_attempts"] = _as_int("proposal_attempts", resolved["proposal_attempts"], 1)
    resolved["callback_every"] = _as_int("callback_every", resolved["callback_every"], 1)

    if (
        resolved["cooling"] == "budget"
        and resolved["max_evaluations"] is None
        and resolved["max_iterations"] is None
        and resolved["time_budget_s"] is None
    ):
        raise ValueError(
            "cooling='budget' needs at least one of max_evaluations, max_iterations, time_budget_s"
        )
    if resolved["t0"] is not None and resolved["t_min"] is not None:
        if resolved["t_min"] >= resolved["t0"]:
            raise ValueError("t_min must be smaller than t0")
    return resolved


def solve(
    problem: Problem,
    params: dict[str, Any],
    seed: int,
    callback: Callable[[ProgressEvent], bool] | None = None,
) -> SolveResult:
    """Run SA with the frozen shared signature."""

    return solve_from(problem, params, seed, callback)


def solve_from(
    problem: Problem,
    params: dict[str, Any],
    seed: int,
    callback: Callable[[ProgressEvent], bool] | None = None,
    *,
    initial_solution: Solution | None = None,
    movable_events: Sequence[int] | None = None,
    penalty: PenaltyTerm | None = None,
    _debug_check_conflicts: bool = False,
) -> SolveResult:
    """Run SA, optionally warm-started and restricted to a movable event set.

    ``movable_events`` locks every other event: it is never proposed as the moved
    event or as a swap partner, and its placement in the result is bit-identical
    to the input.  ``penalty`` adds a repair perturbation term to the objective
    used for acceptance, calibration, logging and best tracking while leaving
    ``SolveResult.best_cost`` as the true shared evaluation.  With
    ``penalty=None`` behaviour is bit-for-bit unchanged.  Keeping all three
    extra arguments keyword-only preserves the frozen public signature.
    """

    resolved = resolve_params(params)
    started = perf_counter()
    streams = make_streams(seed, SA_STREAM_NAMES)
    context = build_context(problem)
    counter = EvalCounter()
    budget = Budget(resolved["time_budget_s"], resolved["max_evaluations"], counter)
    timing = {
        "calibration": 0.0,
        "proposal": 0.0,
        "delta": 0.0,
        "apply": 0.0,
        "conflict_refresh": 0.0,
        "bookkeeping": 0.0,
    }

    movable = _validate_movable(problem, movable_events)
    init_started = perf_counter()
    if initial_solution is None:
        init_seed = int(streams["init"].integers(0, 2**63 - 1))
        solution = constructive_solution(
            problem,
            init_seed,
            resolved["constructive_rcl"],
            resolved["order_noise"],
            context,
        )
    else:
        if len(initial_solution.placements) != len(problem.events):
            raise ValueError("warm-start solution length does not match the problem")
        solution = initial_solution.clone()
    counter.add_full()
    initial_total, initial_hv = current_cost(problem, solution)
    timing["bookkeeping"] += perf_counter() - init_started
    init_stats = {
        "hv": int(initial_hv),
        "cost": float(initial_total),
        "soft": float(initial_total - context.hard_weight * initial_hv),
        "warm_start": bool(initial_solution is not None),
    }

    current_penalty = float(penalty.value()) if penalty is not None else 0.0
    best_penalty = current_penalty
    best_objective = float(initial_total) + current_penalty
    current_objective = best_objective
    best_hv = int(initial_hv)
    best_placements = list(solution.placements)
    first_feasible_time: float | None = None
    first_feasible_evals: int | None = None
    first_feasible_row: int | None = None
    if initial_hv == 0:
        first_feasible_time = budget.elapsed_s
        first_feasible_evals = counter.total

    selector = MoveSelector(
        problem,
        resolved["move_mix"],
        resolved["conflict_bias_q"],
        resolved["proposal_attempts"],
        movable,
    )

    conflict_started = perf_counter()
    conflict_set = _conflict_set(problem, solution, int(initial_hv))
    timing["conflict_refresh"] += perf_counter() - conflict_started

    calibration_info: dict[str, Any]
    if resolved["t0"] is not None:
        t0 = float(resolved["t0"])
        calibration_info = {"given": True}
    else:
        calibration_started = perf_counter()
        requested_moves = int(resolved["calibration_moves"])
        clamped_moves = requested_moves
        if resolved["max_evaluations"] is not None:
            clamped_moves = min(requested_moves, max(0, resolved["max_evaluations"] - counter.total))
        if clamped_moves >= 1:
            calibration_selector = MoveSelector(
                problem,
                resolved["move_mix"],
                resolved["conflict_bias_q"],
                resolved["proposal_attempts"],
                movable,
            )

            def _sampler(rng: Any, _sel: MoveSelector = calibration_selector) -> Any:
                if budget.exhausted() is not None:
                    return None
                return _sel.propose(problem, solution, conflict_set, rng)

            calibration = calibrate_t0(
                problem,
                solution,
                streams["calibration"],
                counter,
                n_moves=clamped_moves,
                target_accept=float(resolved["t0_accept"]),
                move_sampler=_sampler,
                penalty=penalty,
            )
        else:
            calibration = CalibrationResult(
                t0=0.05,
                n_sampled=0,
                n_worsening_used=0,
                mean_worsening_delta=0.0,
                achieved_accept=0.0,
                fallback=True,
            )
        timing["calibration"] += perf_counter() - calibration_started
        t0 = float(calibration.t0)
        calibration_info = calibration.to_dict()
        calibration_info["requested_moves"] = requested_moves
        calibration_info["clamped_moves"] = clamped_moves
        calibration_info["clamped"] = clamped_moves < requested_moves

    if resolved["t_min"] is not None:
        t_min = float(resolved["t_min"])
        if t_min >= t0:
            raise ValueError("t_min must be smaller than the calibrated t0")
    else:
        t_min = float(resolved["t_min_ratio"]) * t0
    if t_min <= 0.0 or t_min >= t0:
        raise ValueError("resolved T_min must be positive and smaller than T_0")

    schedule: GeometricSchedule | BudgetSchedule
    if resolved["cooling"] == "geometric":
        schedule = GeometricSchedule(t0, t_min, float(resolved["alpha"]))
    else:
        schedule = BudgetSchedule(t0, t_min)
    temperature = t0
    moves_per_temp = max(20, int(round(float(resolved["moves_per_temp_factor"]) * len(problem.events))))

    history: list[dict[str, float]] = []
    iteration = 0
    temperature_steps = 0
    reheats = 0
    steps_since_improvement = 0
    accepted_total = 0
    evaluated_total = 0
    worsening_proposed = 0
    worsening_accepted = 0
    post_feasible = initial_hv == 0
    post_feasible_proposals = 0
    post_feasible_hard_increasing = 0
    post_feasible_hard_increasing_accepted = 0
    post_feasible_other_proposals = 0
    post_feasible_other_accepted = 0
    consecutive_failed_proposals = 0
    last_emit = 0
    stop_reason: StopReason | None = None

    def acceptance_rate(accepted: int, proposed: int) -> float:
        return float(accepted) / proposed if proposed else 0.0

    def append_row(step_accepted: int, step_proposed: int) -> None:
        nonlocal first_feasible_row
        history.append(
            {
                "iteration": float(iteration),
                "evaluations": float(counter.total),
                "elapsed_s": float(budget.elapsed_s),
                "temperature": float(temperature),
                "current_cost": float(current_objective),
                "best_cost": float(best_objective),
                "best_hv": float(best_hv),
                "best_soft": float(best_objective - context.hard_weight * best_hv),
                "acceptance_rate": acceptance_rate(step_accepted, step_proposed),
            }
        )
        if first_feasible_row is None and best_hv == 0:
            first_feasible_row = len(history) - 1

    def emit() -> bool:
        if callback is None:
            return True
        extra: dict[str, float] = {
            "temperature": float(temperature),
            "acceptance_rate": float(acceptance_rate(accepted_in_step, proposed_in_step)),
            "reheats": float(reheats),
            "progress": float(_progress_fraction(resolved, counter, iteration, budget, t0, t_min, temperature, schedule)),
        }
        if penalty is not None:
            extra["penalty"] = float(current_penalty)
            extra["penalty_included"] = 1.0
        event = ProgressEvent(
            algorithm="sa",
            step=int(iteration),
            elapsed_s=float(budget.elapsed_s),
            evaluations=int(counter.total),
            best_cost=float(best_objective),
            best_hv=int(best_hv),
            best_soft=float(best_objective - context.hard_weight * best_hv),
            current_cost=float(current_objective),
            extra=extra,
        )
        return callback(event) is not False

    current_total, current_hv = initial_total, initial_hv
    accepted_in_step = 0
    proposed_in_step = 0
    append_row(0, 0)
    if not emit():
        stop_reason = "callback_stop"

    while stop_reason is None:
        accepted_in_step = 0
        proposed_in_step = 0
        best_before_step = best_objective
        for _ in range(moves_per_temp):
            stop_reason = _stop_before_proposal(resolved, counter, iteration, budget)
            if stop_reason is not None:
                break

            proposal_started = perf_counter()
            move = selector.propose(problem, solution, conflict_set, streams["moves"])
            timing["proposal"] += perf_counter() - proposal_started
            if move is None:
                consecutive_failed_proposals += 1
                # Safety net: a move mix that can never produce a legal move
                # would otherwise spin forever because no evaluation is counted.
                if consecutive_failed_proposals > max(1000, moves_per_temp):
                    stop_reason = "stagnation"
                    break
                continue
            consecutive_failed_proposals = 0

            delta_started = perf_counter()
            result = delta_total(problem, solution, move)
            timing["delta"] += perf_counter() - delta_started
            counter.add_delta()
            iteration += 1
            proposed_in_step += 1
            evaluated_total += 1
            penalty_delta = (
                float(penalty.delta(problem, solution, move)) if penalty is not None else 0.0
            )
            objective_delta = float(result.d_total) + penalty_delta
            hard_increasing = result.d_hv > 0
            worsening = objective_delta > 1e-12
            if worsening:
                worsening_proposed += 1
            if post_feasible:
                post_feasible_proposals += 1
                if hard_increasing:
                    post_feasible_hard_increasing += 1
                else:
                    post_feasible_other_proposals += 1

            accept = _metropolis_accept(objective_delta, temperature, streams["accept"])
            if not accept:
                if _debug_check_conflicts:
                    timing["conflict_refresh"] += _assert_conflict_cache(
                        problem, solution, conflict_set, current_hv
                    )
                continue

            apply_started = perf_counter()
            apply_move_inplace(problem, solution, move)
            if penalty is not None:
                penalty.apply(problem, solution, move)
                current_penalty = float(penalty.value())
            timing["apply"] += perf_counter() - apply_started
            current_total, current_hv = result.new_total, result.new_hv
            current_objective = float(current_total) + current_penalty
            accepted_in_step += 1
            accepted_total += 1
            if worsening:
                worsening_accepted += 1
                selector.stats["worsening_accepted"][move.kind] += 1
            elif objective_delta < -1e-12:
                selector.stats["improving"][move.kind] += 1
            selector.stats["accepted"][move.kind] += 1
            if post_feasible:
                if hard_increasing:
                    post_feasible_hard_increasing_accepted += 1
                else:
                    post_feasible_other_accepted += 1

            if current_hv > 0:
                conflict_started = perf_counter()
                conflict_set = _conflict_set(problem, solution, current_hv)
                timing["conflict_refresh"] += perf_counter() - conflict_started
            else:
                conflict_set = []
            if not post_feasible and current_hv == 0:
                post_feasible = True

            if current_hv == 0 and first_feasible_time is None:
                first_feasible_time = budget.elapsed_s
                first_feasible_evals = counter.total
            if current_objective < best_objective - 1e-12:
                best_objective = float(current_objective)
                best_penalty = float(current_penalty)
                best_hv = int(current_hv)
                best_placements = list(solution.placements)

            if _debug_check_conflicts:
                timing["conflict_refresh"] += _assert_conflict_cache(
                    problem, solution, conflict_set, current_hv
                )
                if iteration % 500 == 0:
                    fresh = evaluate(problem, solution)
                    if (
                        fresh.hard_violations != current_hv
                        or abs(fresh.total - current_total) > 1e-9
                    ):
                        raise AssertionError(
                            "incremental cost drifted: "
                            f"{current_total}/{current_hv} != {fresh.total}/{fresh.hard_violations}"
                        )

            if iteration - last_emit >= int(resolved["callback_every"]):
                if not emit():
                    stop_reason = "callback_stop"
                    break
                last_emit = iteration

        bookkeeping_started = perf_counter()
        if proposed_in_step:
            temperature_steps += 1
        append_row(accepted_in_step, proposed_in_step)
        timing["bookkeeping"] += perf_counter() - bookkeeping_started
        if stop_reason is not None:
            break

        # Temperature update happens after logging: the row above reports the
        # temperature that governed the step just completed.
        if isinstance(schedule, GeometricSchedule):
            temperature = schedule.next_temperature(temperature)
            if schedule.floor_reached(temperature):
                stop_reason = "temperature_floor"
        else:
            progress = _progress_fraction(
                resolved, counter, iteration, budget, t0, t_min, temperature, schedule
            )
            temperature = schedule.temperature(progress)
        if stop_reason is not None:
            break

        progress = _progress_fraction(
            resolved, counter, iteration, budget, t0, t_min, temperature, schedule
        )
        if best_objective < best_before_step - 1e-12:
            steps_since_improvement = 0
        else:
            steps_since_improvement += 1

        # Reheating must genuinely raise the temperature and stay inside the
        # allowed progress window (decision B5); otherwise it is pointless.
        if (
            resolved["max_reheats"] > 0
            and reheats < int(resolved["max_reheats"])
            and steps_since_improvement >= int(resolved["reheat_patience"])
            and progress < float(resolved["reheat_until"])
            and temperature < float(resolved["reheat_beta"]) * t0
        ):
            temperature = float(resolved["reheat_beta"]) * t0
            if isinstance(schedule, BudgetSchedule):
                schedule.reheat(progress, temperature)
            if history:
                # Record the reheat at the step boundary where it fired so the
                # history shows the return to beta * T_0.
                history[-1]["temperature"] = float(temperature)
            reheats += 1
            steps_since_improvement = 0

        reheats_exhausted = int(resolved["max_reheats"]) == 0 or reheats >= int(resolved["max_reheats"])
        if (
            resolved["stagnation_steps"] is not None
            and best_hv == 0
            and progress >= float(resolved["stagnation_min_progress"])
            and reheats_exhausted
            and steps_since_improvement >= int(resolved["stagnation_steps"])
        ):
            stop_reason = "stagnation"

    # Budget mode always lands exactly on T_min when the budget used up; make
    # the reported final temperature match even if the cap stopped us mid-step.
    final_progress = _progress_fraction(
        resolved, counter, iteration, budget, t0, t_min, temperature, schedule
    )
    if isinstance(schedule, BudgetSchedule):
        temperature = schedule.temperature(final_progress)
        if history:
            history[-1]["temperature"] = float(temperature)
    if stop_reason is None:
        stop_reason = "max_evaluations"

    best_solution = Solution(list(best_placements))
    final_breakdown = evaluate(problem, best_solution)
    verification = verify(problem, best_solution)
    if final_breakdown.hard_violations != verification.hard_violations:
        raise AssertionError(
            "evaluate and verify disagree on hard violations: "
            f"{final_breakdown.hard_violations} != {verification.hard_violations}"
        )
    if first_feasible_row is None and best_hv == 0:
        # The stop row was appended before ``best_hv`` could change, so this is
        # only a safety net for histories thinned below the feasible row.
        first_feasible_row = len(history) - 1

    time_driven = (
        resolved["max_evaluations"] is None
        and resolved["max_iterations"] is None
        and resolved["time_budget_s"] is not None
    )
    extra: dict[str, Any] = {
        "init_stats": init_stats,
        "calibration": calibration_info,
        "schedule": {
            "mode": resolved["cooling"],
            "t0": float(t0),
            "t_min": float(t_min),
            "final_temperature": float(temperature),
            "temperature_steps": int(temperature_steps),
            "reheats": int(reheats),
            "moves_per_temp": int(moves_per_temp),
        },
        "move_stats": deepcopy(selector.stats),
        "acceptance": {
            "overall_rate": acceptance_rate(accepted_total, evaluated_total),
            "worsening_proposed": int(worsening_proposed),
            "worsening_accepted": int(worsening_accepted),
            "post_feasible_proposals": int(post_feasible_proposals),
            "post_feasible_hard_increasing": int(post_feasible_hard_increasing),
            "post_feasible_hard_increasing_rate": acceptance_rate(
                post_feasible_hard_increasing_accepted, post_feasible_hard_increasing
            ),
            "post_feasible_other_acceptance_rate": acceptance_rate(
                post_feasible_other_accepted, post_feasible_other_proposals
            ),
        },
        "timing": {key: float(value) for key, value in timing.items()},
        "eval_time_ms": (
            1000.0 * (timing["delta"] + timing["calibration"]) / counter.delta
            if counter.delta
            else 0.0
        ),
    }
    if penalty is not None:
        extra["penalty_included"] = True
        extra["penalty"] = float(best_penalty)
    return SolveResult(
        algorithm="sa",
        best_solution=best_solution,
        best_cost=final_breakdown,
        verification=verification,
        feasible=verification.is_feasible,
        history=history_sample(history, 2000, first_feasible_row),
        runtime_s=perf_counter() - started,
        seed=int(seed),
        params=resolved,
        evaluations=counter.total,
        full_evaluations=counter.full,
        delta_evaluations=counter.delta,
        stop_reason=stop_reason,
        time_to_first_feasible_s=first_feasible_time,
        evals_to_first_feasible=first_feasible_evals,
        deterministic=not time_driven and stop_reason != "time_budget",
        extra=extra,
    )


def _validate_movable(problem: Problem, movable_events: Sequence[int] | None) -> frozenset[int] | None:
    """Normalise the locked-event mask and reject out-of-range indices early."""

    if movable_events is None:
        return None
    movable = frozenset(int(index) for index in movable_events)
    invalid = sorted(index for index in movable if not 0 <= index < len(problem.events))
    if invalid:
        raise ValueError(f"movable event indices out of range: {invalid[:5]}")
    return movable


def _conflict_set(problem: Problem, solution: Solution, hard_violations: int) -> list[int]:
    """Return the current conflict set, empty when the state is feasible.

    Kept in one helper so the debug assertion and the production path cannot
    disagree about when a recomputation is required.
    """

    if hard_violations <= 0:
        return []
    return conflict_events(problem, solution)


def _assert_conflict_cache(
    problem: Problem,
    solution: Solution,
    cached: Sequence[int],
    current_hv: int,
) -> float:
    """Debug-only invariant: recompute the conflict set and compare exactly.

    Returns the refresh time so the debug path still attributes its cost to
    ``extra["timing"]["conflict_refresh"]``.
    """

    started = perf_counter()
    refreshed = _conflict_set(problem, solution, current_hv)
    elapsed = perf_counter() - started
    if list(cached) != list(refreshed):
        raise AssertionError(f"stale conflict set: {list(cached)} != {list(refreshed)}")
    return elapsed


def _metropolis_accept(
    delta: float,
    temperature: float,
    rng: Any,
) -> bool:
    """Metropolis acceptance; the RNG is consumed only for worsening moves.

    Drawing only when ``delta > 0`` makes the accept-stream consumption a pure
    function of the proposal deltas, which the determinism and stream-usage
    tests rely on.  Neutral moves are accepted to help cross flat regions.
    """

    if delta <= 1e-12:
        return True
    if temperature <= 0.0:
        return False
    return float(rng.random()) < exp(-delta / temperature)


def _stop_before_proposal(
    resolved: dict[str, Any],
    counter: EvalCounter,
    iteration: int,
    budget: Budget,
) -> StopReason | None:
    """Return the first deterministic cap that fires, before time (spec §7.3)."""

    if resolved["max_evaluations"] is not None and counter.total >= int(resolved["max_evaluations"]):
        return "max_evaluations"
    if resolved["max_iterations"] is not None and iteration >= int(resolved["max_iterations"]):
        return "max_iterations"
    if budget.exhausted() == "time_budget":
        return "time_budget"
    return None


def _progress_fraction(
    resolved: dict[str, Any],
    counter: EvalCounter,
    iteration: int,
    budget: Budget,
    t0: float,
    t_min: float,
    temperature: float,
    schedule: GeometricSchedule | BudgetSchedule,
) -> float:
    """Progress in ``[0, 1]``; deterministic caps take priority over time."""

    if resolved["max_evaluations"] is not None:
        return min(1.0, counter.total / int(resolved["max_evaluations"]))
    if resolved["max_iterations"] is not None:
        return min(1.0, iteration / int(resolved["max_iterations"]))
    if resolved["time_budget_s"] is not None:
        return min(1.0, budget.elapsed_s / float(resolved["time_budget_s"]))
    if isinstance(schedule, GeometricSchedule) and temperature > 0.0:
        return min(1.0, max(0.0, log(t0 / temperature) / log(t0 / t_min)))
    return 0.0


def _as_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _as_float(
    name: str,
    value: Any,
    low: float,
    high: float,
    *,
    open_low: bool = False,
    open_high: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    below = value < low or (open_low and value <= low)
    above = value > high or (open_high and value >= high)
    if not isfinite(value) or below or above:
        raise ValueError(f"{name} must be in range")
    return value


def _as_optional_positive_float(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive number or None")
    value = float(value)
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive number or None")
    return value


def _as_optional_int(name: str, value: Any, minimum: int) -> int | None:
    if value is None:
        return None
    return _as_int(name, value, minimum)


def _validate_move_mix(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ValueError("move_mix must be a dict of operator weights")
    unknown = sorted(set(value).difference(MOVE_KINDS))
    if unknown:
        raise ValueError(f"unknown move_mix key(s): {', '.join(unknown)}")
    mix = {kind: 0.0 for kind in MOVE_KINDS}
    for kind, weight in value.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float, np.integer, np.floating)):
            raise ValueError(f"move_mix[{kind!r}] must be a number")
        weight = float(weight)
        if not isfinite(weight) or weight < 0.0:
            raise ValueError(f"move_mix[{kind!r}] must be non-negative")
        mix[kind] = weight
    if sum(mix.values()) <= 0.0:
        raise ValueError("move_mix must have at least one positive weight")
    return mix


__all__ = ["DEFAULT_PARAMS", "SA_STREAM_NAMES", "resolve_params", "solve", "solve_from"]
