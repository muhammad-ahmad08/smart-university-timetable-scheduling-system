"""Shared solver infrastructure: types, budgets, seed streams and fast mirrors.

Spec 4 (SA), Spec 5 (repair), Spec 6 (GUI) and Spec 7 (experiments) import the
types in this module unchanged.  Keeping evaluation counting, history sampling
and the numpy mirrors in one place is what makes the GA/SA comparison fair: any
advantage a solver has must come from its search logic, not its bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Literal, Sequence

import numpy as np

from timetabler.constraints import CostBreakdown, conflict_events
from timetabler.model import (
    Problem,
    Solution,
    VerificationReport,
    adjust_event_occupancy,
    build_cache,
    cache_matches,
)

StopReason = Literal[
    "max_generations",
    "max_iterations",
    "time_budget",
    "max_evaluations",
    "stagnation",
    "temperature_floor",
    "callback_stop",
]

DEFAULT_STREAM_NAMES: tuple[str, ...] = ("init", "selection", "crossover", "mutation", "repair")


@dataclass(frozen=True)
class ProgressEvent:
    """One sampled progress point, consumed by the GUI and experiment logs."""

    algorithm: Literal["ga", "sa"]
    step: int
    elapsed_s: float
    evaluations: int
    best_cost: float
    best_hv: int
    best_soft: float
    current_cost: float
    extra: dict[str, float]


@dataclass
class SolveResult:
    """Frozen result schema shared by every solver.

    ``best_cost`` and ``verification`` are recomputed from scratch at the end of
    a run, so a reported "feasible" timetable never relies on incremental state.
    """

    algorithm: Literal["ga", "sa"]
    best_solution: Solution
    best_cost: CostBreakdown
    verification: VerificationReport
    feasible: bool
    history: list[dict[str, float]]
    runtime_s: float
    seed: int
    params: dict[str, Any]
    evaluations: int
    full_evaluations: int
    delta_evaluations: int
    stop_reason: StopReason
    time_to_first_feasible_s: float | None
    evals_to_first_feasible: int | None
    deterministic: bool
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary without placements (Spec 7 run records)."""

        by_constraint: dict[str, int] = {}
        for violation in self.verification.violations:
            by_constraint[violation.constraint_id] = by_constraint.get(violation.constraint_id, 0) + 1
        return {
            "algorithm": self.algorithm,
            "feasible": self.feasible,
            "runtime_s": float(self.runtime_s),
            "seed": int(self.seed),
            "params": _json_safe(self.params),
            "evaluations": int(self.evaluations),
            "full_evaluations": int(self.full_evaluations),
            "delta_evaluations": int(self.delta_evaluations),
            "stop_reason": self.stop_reason,
            "time_to_first_feasible_s": self.time_to_first_feasible_s,
            "evals_to_first_feasible": self.evals_to_first_feasible,
            "deterministic": bool(self.deterministic),
            "best_cost": {
                "hard_violations": int(self.best_cost.hard_violations),
                "hard_penalty": float(self.best_cost.hard_penalty),
                "total": float(self.best_cost.total),
                "soft_raw": _json_safe(self.best_cost.soft_raw),
                "soft_normalized": _json_safe(self.best_cost.soft_normalized),
                "soft_weighted": _json_safe(self.best_cost.soft_weighted),
                "hard_by_type": _json_safe(self.best_cost.hard_by_type),
            },
            "verification": {
                "hard_violations": int(self.verification.hard_violations),
                "is_feasible": bool(self.verification.is_feasible),
                "violation_count": len(self.verification.violations),
                "by_constraint": by_constraint,
            },
            "history": _json_safe(self.history),
            "extra": _json_safe(self.extra),
        }


SolveCallback = Callable[[ProgressEvent], bool] | None


class EvalCounter:
    """Count full and incremental evaluations with the fair-comparison rule.

    A full evaluation is one cache build / ``evaluate`` / cold ``current_cost``;
    a delta evaluation is one ``delta_total`` call or one applied in-place move
    whose updated cost is used.  Both are reported because one delta is cheaper
    than one full evaluation and the report must say so honestly.
    """

    def __init__(self) -> None:
        self.full = 0
        self.delta = 0

    def add_full(self, n: int = 1) -> None:
        """Record ``n`` full evaluations (cache build / evaluate)."""

        self.full += n

    def add_delta(self, n: int = 1) -> None:
        """Record ``n`` incremental evaluations (delta / applied move)."""

        self.delta += n

    @property
    def total(self) -> int:
        return self.full + self.delta


class Budget:
    """Wall-clock and evaluation caps checked after every counted evaluation."""

    def __init__(
        self,
        time_budget_s: float | None,
        max_evaluations: int | None,
        counter: EvalCounter,
    ) -> None:
        self.time_budget_s = time_budget_s
        self.max_evaluations = max_evaluations
        self.counter = counter
        self._started = perf_counter()
        self._deadline = None if time_budget_s is None else self._started + max(0.0, time_budget_s)

    @property
    def elapsed_s(self) -> float:
        return perf_counter() - self._started

    def exhausted(self) -> StopReason | None:
        """Return the stop reason, preferring the deterministic evaluation cap."""

        if self.max_evaluations is not None and self.counter.total >= self.max_evaluations:
            return "max_evaluations"
        if self._deadline is not None and perf_counter() >= self._deadline:
            return "time_budget"
        return None


def make_streams(
    seed: int,
    names: Sequence[str] = DEFAULT_STREAM_NAMES,
) -> dict[str, np.random.Generator]:
    """Derive one independent generator per concern from ``SeedSequence(seed)``.

    Changing one operator's parameters in an ablation must not perturb the
    initial population or another operator's draws, so each concern gets its
    own spawned stream.  Spec 4 passes its own ``names`` tuple through the same
    function and therefore inherits identical seeding semantics.
    """

    children = np.random.SeedSequence(seed).spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children)}


def history_sample(
    rows: list[dict[str, float]],
    max_rows: int = 2000,
    first_feasible_row: int | None = None,
) -> list[dict[str, float]]:
    """Thin history to at most ``max_rows`` while preserving key rows.

    The first row, the last row and the row where the first feasible solution
    appeared are always kept; the rest is an evenly spaced subset.  Spec 7 writes
    these rows straight to CSV, so silently dropping the feasibility event would
    corrupt the time-to-feasible plots.
    """

    if len(rows) <= max_rows:
        return [dict(row) for row in rows]
    if max_rows <= 0:
        return []
    mandatory = {0, len(rows) - 1}
    if first_feasible_row is not None and 0 <= first_feasible_row < len(rows):
        mandatory.add(int(first_feasible_row))
    mandatory = set(sorted(mandatory)[:max_rows])
    remaining = max_rows - len(mandatory)
    indices = set(mandatory)
    if remaining > 0:
        interior = np.linspace(0, len(rows) - 1, remaining + 2, dtype=int)[1:-1]
        indices.update(int(index) for index in interior)
    return [dict(rows[index]) for index in sorted(indices)]


@dataclass(frozen=True)
class SolverContext:
    """Numpy mirrors of the problem domains, built once per solve.

    Built explicitly and passed to operators rather than cached at module level:
    a stale context keyed on ``id(problem)`` would silently pair one problem's
    domains with another's occupancy.
    """

    problem: Problem
    dom_start: tuple[np.ndarray, ...]
    dom_room: tuple[np.ndarray, ...]
    dom_static: tuple[np.ndarray, ...]
    event_cells: tuple[np.ndarray, ...]
    slots_per_day: int
    total_slots: int
    hard_weight: float
    has_h10_rules: bool


def build_context(problem: Problem) -> SolverContext:
    """Build the per-event domain arrays and exact separable static costs.

    ``dom_static[e][k]`` is the weighted contribution of S3, S7, S8, S9 and S11
    for placement ``k`` of event ``e``.  It is computed vectorised because the
    constructive heuristic scores every placement of every event; doing the same
    work through ``separable_soft_raw`` per candidate would miss the 0.25 s
    construction target.  A test cross-checks the vectorised values against the
    scalar reference for every placement.
    """

    config = problem.config
    total_slots = config.total_slots
    slots_per_day = config.slots_per_day
    room_count = len(problem.room_ids)
    teacher_count = len(problem.teacher_ids)

    dom_start: list[np.ndarray] = []
    dom_room: list[np.ndarray] = []
    event_cells: list[np.ndarray] = []
    for event in problem.events:
        domain = np.asarray(problem.domains[event.event_id], dtype=np.int32)
        dom_start.append(domain[:, 0])
        dom_room.append(domain[:, 1])
        event_cells.append(np.arange(event.duration, dtype=np.int32))

    # Per-slot S3 cost for each teacher: avoid is expensive, an unused
    # preference is mildly expensive, everything else is free.
    status_cost = np.zeros((teacher_count, total_slots), dtype=np.float64)
    for teacher_idx, teacher_id in enumerate(problem.teacher_ids):
        has_preference = problem.teacher_has_preferences[teacher_idx]
        for slot in range(total_slots):
            status = problem.dataset.status_for(teacher_id, slot)
            if status == "avoid":
                status_cost[teacher_idx, slot] = 1.0
            elif status == "available" and has_preference:
                status_cost[teacher_idx, slot] = 0.25
    friday_mask = np.zeros(total_slots, dtype=bool)
    friday_mask[list(config.friday_break_slots)] = True
    reserved_mask = np.zeros(total_slots, dtype=bool)
    reserved_mask[list(config.reserved_blocks)] = True
    capacities = np.asarray(
        [problem.dataset.rooms[room_id].capacity for room_id in problem.room_ids], dtype=np.float64
    )

    weights = config.weights
    norms = problem.soft_norms

    def weighted(term: str, values: np.ndarray) -> np.ndarray:
        norm = norms.get(term, 0.0)
        if norm <= 0:
            return np.zeros_like(values, dtype=np.float64)
        return values * (weights.get(term, 0.0) / norm)

    dom_static: list[np.ndarray] = []
    for event_idx, event in enumerate(problem.events):
        starts = dom_start[event_idx]
        rooms = dom_room[event_idx]
        offsets = event_cells[event_idx]
        slots = starts[:, None] + offsets[None, :]
        s3 = status_cost[problem.event_teacher[event_idx]][slots].sum(axis=1)
        s7 = np.where(
            event.course_type == "lecture",
            ((starts % slots_per_day) + event.duration == slots_per_day).astype(np.float64),
            0.0,
        )
        s8 = friday_mask[slots].any(axis=1).astype(np.float64)
        s9 = reserved_mask[slots].any(axis=1).astype(np.float64)
        s11 = np.maximum(0.0, (capacities[rooms] - event.audience_size) / capacities[rooms])
        dom_static.append(
            weighted("S3", s3)
            + weighted("S7", s7)
            + weighted("S8", s8)
            + weighted("S9", s9)
            + weighted("S11", s11)
        )

    return SolverContext(
        problem=problem,
        dom_start=tuple(dom_start),
        dom_room=tuple(dom_room),
        dom_static=tuple(dom_static),
        event_cells=tuple(event_cells),
        slots_per_day=slots_per_day,
        total_slots=total_slots,
        hard_weight=config.hard_weight,
        has_h10_rules=bool(problem.hard_rules),
    )


@dataclass
class LightOccupancy:
    """Tiny teacher/section/room count tables owned by the solver layer.

    This is deliberately not ``Solution._cache``: it is rebuilt freely from a
    solution and mutated during construction, mutation and repair without
    affecting the authoritative cache until the next full evaluation.
    """

    teacher: np.ndarray
    section: np.ndarray
    room: np.ndarray

    @classmethod
    def empty(cls, problem: Problem) -> LightOccupancy:
        total = problem.config.total_slots
        return cls(
            np.zeros((len(problem.teacher_ids), total), dtype=np.int16),
            np.zeros((len(problem.section_ids), total), dtype=np.int16),
            np.zeros((len(problem.room_ids), total), dtype=np.int16),
        )

    @classmethod
    def from_cache(cls, cache) -> LightOccupancy:
        """Copy the occupancy arrays out of an evaluated solution's cache."""

        return cls(cache.teacher_occ.copy(), cache.section_occ.copy(), cache.room_occ.copy())

    @classmethod
    def from_solution(cls, problem: Problem, solution: Solution) -> LightOccupancy:
        """Copy occupancy from the solution cache, rebuilding only if stale."""

        if cache_matches(problem, solution, solution._cache):
            return cls.from_cache(solution._cache)
        return cls.from_cache(build_cache(problem, solution))

    def add(self, problem: Problem, event_idx: int, placement: tuple[int, int], amount: int = 1) -> None:
        """Add (or subtract) one event's cells from all three tables."""

        adjust_event_occupancy(problem, (self.teacher, self.section, self.room), event_idx, placement, amount)

    def apply_move(
        self,
        problem: Problem,
        event_idx: int,
        old_placement: tuple[int, int],
        new_placement: tuple[int, int],
    ) -> None:
        """Move one event's cells from ``old_placement`` to ``new_placement``."""

        self.add(problem, event_idx, old_placement, -1)
        self.add(problem, event_idx, new_placement, 1)


def vector_clash_counts(
    ctx: SolverContext,
    occ: LightOccupancy,
    event_idx: int,
    exclude_current: tuple[int, int] | None = None,
) -> np.ndarray:
    """Marginal H1+H2+H4 incidents for every placement in one event's domain.

    Adding an event to a cell that already holds ``c`` others adds exactly ``c``
    pair incidents, so summing occupancy counts over the event's cells gives the
    true marginal HV change.  ``exclude_current`` removes the event's own cells
    when it is already placed, which is what repair needs to compare staying put
    against moving.  With custom H10 rules the vector cannot see them; callers
    fall back to ``clash_count_for`` + ``delta_total`` for full correctness.
    """

    problem = ctx.problem
    starts = ctx.dom_start[event_idx]
    rooms = ctx.dom_room[event_idx]
    offsets = ctx.event_cells[event_idx]
    slots = starts[:, None] + offsets[None, :]
    counts = occ.teacher[problem.event_teacher[event_idx]][slots].sum(axis=1)
    counts = counts + occ.room[rooms[:, None], slots].sum(axis=1)
    for section in problem.event_sections[event_idx]:
        counts = counts + occ.section[section][slots].sum(axis=1)
    if exclude_current is not None:
        current_start, current_room = exclude_current
        # The event itself still occupies its current cells, so any candidate
        # whose slots overlap them would otherwise count the event as a clash.
        # Teacher and section rows always contain it; the room row only does so
        # when the candidate keeps the same room.
        overlap = ((slots >= current_start) & (slots < current_start + int(offsets.size))).sum(axis=1)
        counts = counts - overlap * (1 + len(problem.event_sections[event_idx]))
        counts = counts - overlap * (rooms == current_room)
    return counts.astype(np.int32, copy=False)


def conflict_event_indices(
    problem: Problem,
    ctx: SolverContext,
    occ: LightOccupancy,
    solution: Solution,
) -> list[int]:
    """Return sorted events involved in H1/H2/H4 clashes, from ``occ``.

    Equivalent to ``conflict_events`` but reads the solver's own occupancy
    tables, avoiding a cache rebuild on every repair step.  H10 rules cannot be
    inferred from occupancy, so the authoritative Spec 2 function is used when
    custom rules are present.
    """

    if ctx.has_h10_rules:
        return conflict_events(problem, solution)
    conflicts: list[int] = []
    total_slots = ctx.total_slots
    room_count = len(problem.room_ids)
    for index, event in enumerate(problem.events):
        start, room_idx = solution.placements[index]
        teacher_row = occ.teacher[problem.event_teacher[index]]
        room_row = occ.room[room_idx] if 0 <= room_idx < room_count else None
        section_rows = [occ.section[section] for section in problem.event_sections[index]]
        for slot in range(max(0, start), min(start + event.duration, total_slots)):
            if int(teacher_row[slot]) > 1:
                conflicts.append(index)
                break
            if room_row is not None and int(room_row[slot]) > 1:
                conflicts.append(index)
                break
            if any(int(row[slot]) > 1 for row in section_rows):
                conflicts.append(index)
                break
    return conflicts


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays to JSON-serialisable values."""

    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value
