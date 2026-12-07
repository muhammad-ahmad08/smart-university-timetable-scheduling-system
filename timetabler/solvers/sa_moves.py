"""SA move selection: PRD move mix with optional conflict-biased event choice.

Uniform proposals rarely touch the handful of clashing events at the start of a
run, so half of the proposals (``conflict_bias_q = 0.5``) target the current
conflict set while the rest keep exploring.  The selector owns no solution
state: the driver supplies the conflict set, which keeps the stale-cache risk in
one place and lets the debug flag verify it independently.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from timetabler.constraints import sample_legal_move
from timetabler.model import Move, Problem, Solution

MOVE_KINDS: tuple[str, ...] = ("relocate", "swap", "room", "day", "lab_swap")


class MoveSelector:
    """Draw one legal move per proposal using only the supplied RNG stream.

    ``movable`` restricts every draw (event and swap partner) to the given
    indices; Spec 5 uses this to lock unaffected events.  Statistics are kept
    here because the driver already owns acceptance bookkeeping, and a single
    mutable dict keeps ``extra["move_stats"]`` assembly trivial.
    """

    def __init__(
        self,
        problem: Problem,
        move_mix: dict[str, float],
        conflict_bias_q: float,
        proposal_attempts: int,
        movable: frozenset[int] | None = None,
    ) -> None:
        if proposal_attempts < 1:
            raise ValueError("proposal_attempts must be at least 1")
        if not 0.0 <= float(conflict_bias_q) <= 1.0:
            raise ValueError("conflict_bias_q must be in [0, 1]")
        unknown = sorted(set(move_mix).difference(MOVE_KINDS))
        if unknown:
            raise ValueError(f"unknown move_mix key(s): {', '.join(unknown)}")
        weights = {kind: float(move_mix.get(kind, 0.0)) for kind in MOVE_KINDS}
        if any(weight < 0.0 for weight in weights.values()):
            raise ValueError("move_mix weights must be non-negative")
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError("move_mix must have at least one positive weight")
        self.problem = problem
        self.conflict_bias_q = float(conflict_bias_q)
        self.proposal_attempts = int(proposal_attempts)
        self._weights = weights
        self._total_weight = total
        if movable is None:
            self._movable: frozenset[int] | None = None
            self._movable_indices: tuple[int, ...] | None = None
        else:
            valid = frozenset(index for index in movable if 0 <= index < len(problem.events))
            self._movable = valid
            self._movable_indices = tuple(sorted(valid))
        self.stats: dict[str, Any] = {
            "proposed": {kind: 0 for kind in MOVE_KINDS},
            "accepted": {kind: 0 for kind in MOVE_KINDS},
            "improving": {kind: 0 for kind in MOVE_KINDS},
            "worsening_accepted": {kind: 0 for kind in MOVE_KINDS},
            "proposal_failed": 0,
            "conflict_biased_picks": 0,
            "uniform_picks": 0,
        }

    def propose(
        self,
        problem: Problem,
        solution: Solution,
        conflict_set: Sequence[int],
        rng: np.random.Generator,
    ) -> Move | None:
        """Return one legal move, or ``None`` after a bounded number of attempts.

        A failed proposal is counted in ``stats["proposal_failed"]`` and consumes
        no evaluation: only a move that reaches ``delta_total`` is an evaluation.
        """

        if not problem.events:
            return None
        if self._movable_indices is not None and not self._movable_indices:
            return None
        biased = False
        biased_pool: list[int] = []
        # Draw once per proposal so the stream consumption is independent of
        # whether a conflict set exists (spec §6 step 1).
        bias_draw = float(rng.random())
        if conflict_set and bias_draw < self.conflict_bias_q:
            biased_pool = [
                index
                for index in conflict_set
                if 0 <= index < len(problem.events)
                and (self._movable is None or index in self._movable)
            ]
            biased = bool(biased_pool)

        for _ in range(self.proposal_attempts):
            index = self._pick_event(problem, rng, biased_pool if biased else None)
            kind = self.pick_kind(rng)
            event = problem.events[index]
            if kind == "lab_swap" and event.duration != 3:
                # The PRD's lab block swap is only meaningful for 3-slot labs;
                # falling back keeps the proposal useful instead of skipping it.
                kind = "relocate"
            move = sample_legal_move(
                problem,
                solution,
                rng,
                kind,
                event_idx=index,
                attempts=self.proposal_attempts,
                allowed=self._movable,
            )
            if move is None:
                continue
            self.stats["proposed"][move.kind] += 1
            if biased:
                self.stats["conflict_biased_picks"] += 1
            else:
                self.stats["uniform_picks"] += 1
            return move

        self.stats["proposal_failed"] += 1
        return None

    def _pick_event(
        self,
        problem: Problem,
        rng: np.random.Generator,
        biased_pool: list[int] | None,
    ) -> int:
        if biased_pool:
            return int(biased_pool[int(rng.integers(len(biased_pool)))])
        if self._movable_indices is not None:
            return int(self._movable_indices[int(rng.integers(len(self._movable_indices)))])
        return int(rng.integers(len(problem.events)))

    def pick_kind(self, rng: np.random.Generator) -> str:
        """Weighted kind draw; zero-weight kinds are never selected.

        Exposed (rather than private) so the mix distribution can be tested
        independently of the lab-swap-to-relocate fallback: returned moves are
        classified by their actual kind, which is intentionally not the mix
        when a fallback fires.
        """

        draw = float(rng.random()) * self._total_weight
        cumulative = 0.0
        for kind in MOVE_KINDS:
            cumulative += self._weights[kind]
            if draw < cumulative:
                return kind
        # Floating-point slack only: return the last positive-weight kind.
        for kind in reversed(MOVE_KINDS):
            if self._weights[kind] > 0.0:
                return kind
        raise AssertionError("move_mix has no positive weight")


__all__ = ["MOVE_KINDS", "MoveSelector"]
