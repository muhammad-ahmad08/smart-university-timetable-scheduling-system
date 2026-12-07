"""Most-constrained-first constructive heuristic with a restricted candidate list.

PRD §4.6 requires at least half of the GA population to be built constructively
and SA to start from the same construction.  Scoring every placement with
``vector_clash_counts`` keeps this fast enough to seed a population inside a
60 s budget; a per-placement Python loop over ``clash_count_for`` would not.
"""

from __future__ import annotations

from math import ceil

import numpy as np

from timetabler.model import Problem, Solution, most_constrained_order, random_solution
from timetabler.solvers.common import LightOccupancy, SolverContext, build_context, vector_clash_counts

RCL_CHOICES: tuple[int, ...] = (2, 3, 4)
ORDER_NOISE_CHOICES: tuple[float, ...] = (0.05, 0.1, 0.2)


def greedy_solution(problem: Problem, ctx: SolverContext | None = None) -> Solution:
    """Seed-independent greedy baseline (RCL 1, no order jitter).

    This is the report's "what does search add over a greedy start?" row, so it
    must not depend on any random stream.
    """

    context = ctx if ctx is not None else build_context(problem)
    return _construct(problem, context, np.random.default_rng(0), rcl_size=1, order_noise=0.0)


def constructive_solution(
    problem: Problem,
    seed: int,
    rcl_size: int = 3,
    order_noise: float = 0.1,
    ctx: SolverContext | None = None,
) -> Solution:
    """Build one randomised-greedy timetable from an explicit seed.

    ``rcl_size`` widens the choice beyond the single best score and
    ``order_noise`` jitters the most-constrained order; both exist so the
    seeded individuals differ from each other without losing the heuristic's
    feasibility advantage.
    """

    if rcl_size < 1:
        raise ValueError("rcl_size must be at least 1")
    if order_noise < 0:
        raise ValueError("order_noise cannot be negative")
    context = ctx if ctx is not None else build_context(problem)
    return _construct(problem, context, np.random.default_rng(seed), rcl_size, order_noise)


def initial_population(
    problem: Problem,
    ctx: SolverContext,
    size: int,
    constructive_fraction: float,
    streams: dict[str, np.random.Generator],
) -> list[Solution]:
    """Create the first GA generation: constructive individuals then random ones.

    Per-individual seeds are drawn from ``streams["init"]`` so the population is
    a pure function of ``(problem, seed, params)``.  Cycling the RCL/noise
    combinations gives variety without extra parameter noise.
    """

    if size <= 0:
        return []
    if not 0.0 <= constructive_fraction <= 1.0:
        raise ValueError("constructive_fraction must be in [0, 1]")
    init_rng = streams["init"]
    n_constructive = min(size, int(ceil(constructive_fraction * size)))
    population: list[Solution] = []
    for index in range(n_constructive):
        seed = int(init_rng.integers(0, 2**63 - 1))
        rcl_size = RCL_CHOICES[index % len(RCL_CHOICES)]
        order_noise = ORDER_NOISE_CHOICES[(index // len(RCL_CHOICES)) % len(ORDER_NOISE_CHOICES)]
        population.append(constructive_solution(problem, seed, rcl_size, order_noise, ctx))
    for _ in range(size - n_constructive):
        seed = int(init_rng.integers(0, 2**63 - 1))
        population.append(random_solution(problem, seed))
    return population


def _construct(
    problem: Problem,
    ctx: SolverContext,
    rng: np.random.Generator,
    rcl_size: int,
    order_noise: float,
) -> Solution:
    order = np.asarray(most_constrained_order(problem), dtype=np.int64)
    if order_noise > 0:
        key = order.astype(np.float64) + rng.uniform(0.0, order_noise * len(order), size=len(order))
        order = np.argsort(key, kind="stable")

    occupancy = LightOccupancy.empty(problem)
    # Unassigned events keep a placeholder placement; the H10 fallback ignores
    # them, and the fast path never reads them.
    placements = [problem.domains[event.event_id][0] for event in problem.events]
    assigned = np.zeros(len(problem.events), dtype=bool)

    for raw_index in order:
        event_idx = int(raw_index)
        if ctx.has_h10_rules:
            clashes = _partial_clash_counts(problem, placements, assigned, event_idx)
        else:
            clashes = vector_clash_counts(ctx, occupancy, event_idx)
        scores = ctx.hard_weight * clashes + ctx.dom_static[event_idx]
        candidate_idx = _choose_from_rcl(scores, rcl_size, rng)
        placement = (int(ctx.dom_start[event_idx][candidate_idx]), int(ctx.dom_room[event_idx][candidate_idx]))
        placements[event_idx] = placement
        assigned[event_idx] = True
        occupancy.add(problem, event_idx, placement)
    return Solution.from_placements(placements)


def _choose_from_rcl(scores: np.ndarray, rcl_size: int, rng: np.random.Generator) -> int:
    if rcl_size <= 1:
        return int(np.argmin(scores))
    distinct = np.unique(scores)
    threshold = distinct[min(rcl_size, len(distinct)) - 1]
    pool = np.flatnonzero(scores <= threshold)
    return int(pool[int(rng.integers(len(pool)))])


def _partial_clash_counts(
    problem: Problem,
    placements: list[tuple[int, int]],
    assigned: np.ndarray,
    event_idx: int,
) -> np.ndarray:
    """H10 fallback: count clashes against already-placed events only.

    ``clash_count_for`` needs a complete solution, so construction uses this
    direct overlap scan when custom rules make the vectorised path incomplete.
    It is intentionally simple and slow; base datasets have no H10 rules.
    """

    event = problem.events[event_idx]
    domain = problem.domains[event.event_id]
    counts = np.zeros(len(domain), dtype=np.int64)
    for other_idx in np.flatnonzero(assigned):
        other_idx = int(other_idx)
        if other_idx == event_idx:
            continue
        other = problem.events[other_idx]
        other_start, other_room = placements[other_idx]
        section_overlap = len(set(event.section_ids).intersection(other.section_ids))
        for candidate_idx, (start, room_idx) in enumerate(domain):
            overlap = max(start, other_start) < min(start + event.duration, other_start + other.duration)
            if overlap:
                counts[candidate_idx] += int(event.teacher_id == other.teacher_id)
                counts[candidate_idx] += int(room_idx == other_room)
                counts[candidate_idx] += section_overlap
    return counts


__all__ = [
    "ORDER_NOISE_CHOICES",
    "RCL_CHOICES",
    "constructive_solution",
    "greedy_solution",
    "initial_population",
]
