"""Temperature schedules and initial-temperature calibration for SA.

The PRD's geometric default (``alpha = 0.999``) needs about 1.7 million moves to
cool from ``T_0`` to ``T_min``; the experiments run for about 60 s, which is far
too few moves.  The budget-driven schedule therefore spreads the same cooling
over the available budget and guarantees the run ends exactly at ``T_min``,
which is what makes the SA-vs-GA comparison fair.  Geometric cooling stays
available unchanged for the E5 ``alpha`` sweep and PRD fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from typing import Any, Callable

from timetabler.constraints import delta_total
from timetabler.model import Move, Problem, Solution

MoveSampler = Callable[[Any], Move | None]


class GeometricSchedule:
    """PRD schedule: ``T <- alpha * T`` once per temperature step.

    ``floor_reached`` uses a strict comparison so a run that starts exactly at
    ``T_min`` still performs one cooling step before stopping; this matches the
    PRD's "cool, then check" loop order.
    """

    def __init__(self, t0: float, t_min: float, alpha: float) -> None:
        self.t0 = _positive_float("t0", t0)
        self.t_min = _positive_float("t_min", t_min)
        if self.t_min >= self.t0:
            raise ValueError("t_min must be smaller than t0")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)

    def next_temperature(self, current: float) -> float:
        """Return the temperature for the next step; never below zero."""

        return max(0.0, float(current) * self.alpha)

    def floor_reached(self, temperature: float) -> bool:
        """Return whether the temperature has fallen below ``T_min``."""

        return float(temperature) < self.t_min


class BudgetSchedule:
    """Exponential-in-progress cooling in segments (decision B1).

    Each segment starts at ``(t_start, f_start)`` and cools to ``T_min`` at
    ``f = 1``::

        T(f) = t_start * (T_min / t_start) ** ((f - f_start) / (1 - f_start))

    A reheat opens a new segment with a higher start temperature, so the run
    still lands exactly on ``T_min`` when the budget is exhausted.  The schedule
    holds no solver state beyond the current segment, which keeps it unit
    testable and independent of the driver loop.
    """

    def __init__(self, t0: float, t_min: float) -> None:
        self.t0 = _positive_float("t0", t0)
        self.t_min = _positive_float("t_min", t_min)
        if self.t_min >= self.t0:
            raise ValueError("t_min must be smaller than t0")
        self._start_temperature = self.t0
        self._start_progress = 0.0

    @property
    def start_progress(self) -> float:
        return self._start_progress

    @property
    def start_temperature(self) -> float:
        return self._start_temperature

    def temperature(self, progress: float) -> float:
        """Return the temperature at ``progress`` in ``[0, 1]``."""

        fraction = min(1.0, max(0.0, float(progress)))
        if fraction >= 1.0:
            return self.t_min
        if fraction <= self._start_progress:
            return self._start_temperature
        span = 1.0 - self._start_progress
        if span <= 0.0:
            return self.t_min
        exponent = (fraction - self._start_progress) / span
        return self._start_temperature * (self.t_min / self._start_temperature) ** exponent

    def reheat(self, progress: float, t_start: float) -> None:
        """Re-base the current segment to start at ``t_start``.

        ``t_start`` must exceed ``T_min`` or the "reheat" would actually cool;
        the driver checks the temperature condition and only calls this with
        ``beta * T_0``, which satisfies that by construction.
        """

        fraction = min(1.0, max(0.0, float(progress)))
        start = _positive_float("t_start", t_start)
        if start <= self.t_min:
            raise ValueError("a reheat start temperature must exceed T_min")
        if fraction >= 1.0:
            # Nothing left to cool, so a reheat cannot change any future value.
            return
        self._start_temperature = start
        self._start_progress = fraction


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of the ``T_0`` calibration, stored in ``SolveResult.extra``."""

    t0: float
    n_sampled: int
    n_worsening_used: int
    mean_worsening_delta: float
    achieved_accept: float
    fallback: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view for result records and experiment logs."""

        return {
            "t0": float(self.t0),
            "n_sampled": int(self.n_sampled),
            "n_worsening_used": int(self.n_worsening_used),
            "mean_worsening_delta": float(self.mean_worsening_delta),
            "achieved_accept": float(self.achieved_accept),
            "fallback": bool(self.fallback),
        }


def calibrate_t0(
    problem: Problem,
    solution: Solution,
    rng: Any,
    counter: Any,
    *,
    n_moves: int,
    target_accept: float,
    move_sampler: MoveSampler,
    penalty: Any | None = None,
) -> CalibrationResult:
    """Choose ``T_0`` so the initial acceptance of worsening soft moves is ``target_accept``.

    Calibration deliberately ignores moves that add hard violations: their
    delta is about ``W_H = 1000`` and including them would push ``T_0`` into the
    thousands, turning the soft landscape into a random walk.  Feasibility is
    handled by ``W_H`` itself, not by temperature.

    Every ``delta_total`` call is counted as one delta evaluation because
    calibration consumes real budget; sampling is bounded so a pathologically
    unproductive neighbourhood cannot hang the solver.  A repair penalty is
    added to the sampled delta so ``T_0`` reflects the objective the search
    will actually optimise; with ``penalty=None`` the draws and results are
    unchanged.
    """

    if n_moves < 1:
        raise ValueError("n_moves must be at least 1")
    if not 0.0 < target_accept < 1.0:
        raise ValueError("target_accept must be in (0, 1)")

    deltas: list[tuple[float, int]] = []
    sampled = 0
    attempts = 0
    max_attempts = max(100, 20 * n_moves)
    while sampled < n_moves and attempts < max_attempts:
        attempts += 1
        move = move_sampler(rng)
        if move is None:
            continue
        result = delta_total(problem, solution, move)
        counter.add_delta()
        sampled += 1
        step_delta = float(result.d_total)
        if penalty is not None:
            step_delta += float(penalty.delta(problem, solution, move))
        deltas.append((step_delta, int(result.d_hv)))

    hard_bound = float(problem.config.hard_weight) / 2.0
    # A move that adds a hard violation changes the total by about W_H; the
    # explicit d_hv check is authoritative and never needs a second evaluation.
    soft_worsening = [delta for delta, d_hv in deltas if delta > 0.0 and d_hv <= 0]
    used = soft_worsening
    if len(used) < 20:
        # Too few soft-worsening samples: widen to every worsening move that is
        # still below the hard-violation scale, so T_0 stays interpretable.
        used = [delta for delta, _ in deltas if 0.0 < delta < hard_bound]
    if not used:
        return CalibrationResult(
            t0=0.05,
            n_sampled=sampled,
            n_worsening_used=0,
            mean_worsening_delta=0.0,
            achieved_accept=0.0,
            fallback=True,
        )

    mean_delta = sum(used) / len(used)
    t0 = _bisect_acceptance(used, target_accept)
    achieved = _acceptance(used, t0)
    return CalibrationResult(
        t0=float(t0),
        n_sampled=sampled,
        n_worsening_used=len(used),
        mean_worsening_delta=float(mean_delta),
        achieved_accept=float(achieved),
        fallback=False,
    )


def _acceptance(deltas: list[float], temperature: float) -> float:
    """Mean Metropolis acceptance of the given worsening deltas at ``temperature``."""

    if not deltas or temperature <= 0.0:
        return 0.0
    return sum(exp(-delta / temperature) for delta in deltas) / len(deltas)


def _bisect_acceptance(deltas: list[float], target: float) -> float:
    """Bisect ``T`` so ``mean(exp(-delta / T)) == target`` (monotone increasing).

    ``f(T)`` is monotone in ``T`` because every delta is positive.  The upper
    bracket is found by doubling and the interval is narrowed to ``1e-6`` or 60
    iterations, whichever comes first.
    """

    low = 0.0
    high = max(1.0, max(deltas))
    for _ in range(1000):
        if _acceptance(deltas, high) >= target:
            break
        high *= 2.0
    for _ in range(60):
        if high - low <= 1e-6:
            break
        mid = 0.5 * (low + high)
        if _acceptance(deltas, mid) < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number")
    value = float(value)
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive number")
    return value


__all__ = [
    "BudgetSchedule",
    "CalibrationResult",
    "GeometricSchedule",
    "MoveSampler",
    "calibrate_t0",
]
