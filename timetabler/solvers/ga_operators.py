"""Genetic operators: selection, crossover, mutation, bounded repair, diversity.

Every gene is always a placement from its event's precomputed domain, so
children can only violate the counted constraints (H1, H2, H4, H10).  All
randomness comes from the caller-supplied generator; nothing here reads global
state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from timetabler.constraints import clash_count_for, current_cost, delta_total, sample_legal_move
from timetabler.model import Move, Problem, Solution, apply_move_inplace
from timetabler.solvers.common import (
    Budget,
    EvalCounter,
    LightOccupancy,
    SolverContext,
    conflict_event_indices,
    vector_clash_counts,
)

MUTATION_KINDS: tuple[str, ...] = ("relocate", "room", "day", "swap", "lab_swap")


# --------------------------------------------------------------------------- #
# Selection and elitism
# --------------------------------------------------------------------------- #


def tournament_select(costs: np.ndarray, k: int, rng: np.random.Generator) -> int:
    """Pick the cheapest of ``k`` uniform contestants; ties go to the lower index."""

    if k < 1:
        raise ValueError("tournament size must be at least 1")
    contestants = rng.integers(0, len(costs), size=k)
    return int(min((int(index) for index in contestants), key=lambda index: (float(costs[index]), index)))


def roulette_select(costs: np.ndarray, rng: np.random.Generator) -> int:
    """Fitness-proportional selection with fitness ``1 / (1 + cost)``.

    With ``W_H = 1000`` this applies little pressure among individuals at the
    same HV level and strong pressure across levels; the ablation report should
    state that explicitly rather than treat roulette as equivalent to tournament.
    """

    fitness = 1.0 / (1.0 + np.asarray(costs, dtype=np.float64))
    total = float(fitness.sum())
    if not np.isfinite(total) or total <= 0.0:
        return 0
    target = float(rng.random()) * total
    cumulative = np.cumsum(fitness)
    index = int(np.searchsorted(cumulative, target, side="right"))
    return min(index, len(costs) - 1)


def pick_parents(
    costs: np.ndarray,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Return two distinct parent indices using the configured selection mode."""

    if len(costs) < 2:
        return 0, 0
    first = _select(costs, params, rng)
    for _ in range(100):
        second = _select(costs, params, rng)
        if second != first:
            return first, second
    return first, (first + 1) % len(costs)


def _select(costs: np.ndarray, params: dict[str, Any], rng: np.random.Generator) -> int:
    if params["selection"] == "tournament":
        return tournament_select(costs, int(params["tournament_k"]), rng)
    if params["selection"] == "roulette":
        return roulette_select(costs, rng)
    raise ValueError(f"unknown selection mode {params['selection']!r}")


def elite_indices(costs: np.ndarray, elite_count: int) -> list[int]:
    """Return the ``elite_count`` cheapest indices, ties broken by index."""

    count = max(0, min(int(elite_count), len(costs)))
    order = np.argsort(np.asarray(costs, dtype=np.float64), kind="stable")
    return [int(index) for index in order[:count]]


def copy_elites(population: list[Solution], costs: np.ndarray, elite_count: int) -> list[Solution]:
    """Copy elites unchanged, sharing their already-computed cache.

    Elites are never mutated in place (only children are), so sharing the cache
    object is safe and avoids a deep copy of the per-entity breakdown tables.
    """

    return [Solution(list(population[index].placements), population[index]._cache) for index in elite_indices(costs, elite_count)]


# --------------------------------------------------------------------------- #
# Crossover
# --------------------------------------------------------------------------- #


def section_block_children(
    problem: Problem,
    parent_a: Solution,
    parent_b: Solution,
    sections: frozenset[str],
) -> tuple[Solution, Solution]:
    """Exchange every event that touches the chosen sections.

    Keeping a section's whole week together preserves the structure S1/S2/S5
    care about, and a shared elective moves as one unit with all its sections.
    """

    placements_a: list[tuple[int, int]] = []
    placements_b: list[tuple[int, int]] = []
    for event, placement_a, placement_b in zip(problem.events, parent_a.placements, parent_b.placements):
        take_b = bool(set(event.section_ids).intersection(sections))
        placements_a.append(placement_b if take_b else placement_a)
        placements_b.append(placement_a if take_b else placement_b)
    return Solution.from_placements(placements_a), Solution.from_placements(placements_b)


def uniform_children(
    problem: Problem,
    parent_a: Solution,
    parent_b: Solution,
    rng: np.random.Generator,
) -> tuple[Solution, Solution]:
    """Take each gene independently from either parent."""

    mask = rng.random(len(problem.events)) < 0.5
    placements_a: list[tuple[int, int]] = []
    placements_b: list[tuple[int, int]] = []
    for take_b, placement_a, placement_b in zip(mask, parent_a.placements, parent_b.placements):
        placements_a.append(placement_b if take_b else placement_a)
        placements_b.append(placement_a if take_b else placement_b)
    return Solution.from_placements(placements_a), Solution.from_placements(placements_b)


def random_section_subset(problem: Problem, rng: np.random.Generator) -> frozenset[str] | None:
    """Choose a non-empty, proper section subset; ``None`` if impossible."""

    if len(problem.section_ids) < 2:
        return None
    while True:
        mask = rng.random(len(problem.section_ids)) < 0.5
        chosen = [section for section, include in zip(problem.section_ids, mask) if include]
        if 0 < len(chosen) < len(problem.section_ids):
            return frozenset(chosen)


def crossover(
    problem: Problem,
    parent_a: Solution,
    parent_b: Solution,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[Solution, Solution, str]:
    """Produce two children and report which operator was used."""

    if rng.random() >= float(params["p_c"]):
        return (
            Solution.from_placements(parent_a.placements),
            Solution.from_placements(parent_b.placements),
            "clone",
        )
    if rng.random() < float(params["crossover_mix"]):
        sections = random_section_subset(problem, rng)
        if sections is not None:
            first, second = section_block_children(problem, parent_a, parent_b, sections)
            return first, second, "section_block"
    first, second = uniform_children(problem, parent_a, parent_b, rng)
    return first, second, "uniform"


# --------------------------------------------------------------------------- #
# Mutation
# --------------------------------------------------------------------------- #


def mutation_probabilities(params: dict[str, Any]) -> np.ndarray:
    """Normalise ``mutation_mix`` weights into a probability vector."""

    weights = np.asarray([params["mutation_mix"][kind] for kind in MUTATION_KINDS], dtype=np.float64)
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("mutation_mix must have at least one positive weight")
    return weights / total


def mutate(
    problem: Problem,
    ctx: SolverContext,
    solution: Solution,
    occupancy: LightOccupancy,
    params: dict[str, Any],
    rng: np.random.Generator,
    counter: EvalCounter,
    operator_stats: dict[str, Any],
    p_m: float | None = None,
    budget: Budget | None = None,
) -> None:
    """Mutate each selected gene through Spec 2's legal-move sampler.

    No legality logic is duplicated: the sampler and ``apply_move_inplace`` own
    it.  A kind that is impossible for an event falls back to ``relocate``
    rather than silently skipping the gene or looping forever.
    """

    probabilities = mutation_probabilities(params)
    probability = float(params["p_m"] if p_m is None else p_m)
    selected = np.flatnonzero(rng.random(len(problem.events)) < probability)
    for raw_index in selected:
        event_idx = int(raw_index)
        kind = MUTATION_KINDS[int(rng.choice(len(MUTATION_KINDS), p=probabilities))]
        move = sample_legal_move(problem, solution, rng, kind, event_idx=event_idx)
        applied_kind = kind
        if move is None:
            move = sample_legal_move(problem, solution, rng, "relocate", event_idx=event_idx)
            applied_kind = "relocate"
        if move is None:
            operator_stats["mutation_failed"] += 1
            continue
        changed = _changed_placements(problem, solution, move)
        if not changed:
            continue
        apply_move_inplace(problem, solution, move)
        counter.add_delta()
        for index, old_placement in changed:
            occupancy.apply_move(problem, index, old_placement, solution.placements[index])
        operator_stats["mutations_applied"][applied_kind] = (
            operator_stats["mutations_applied"].get(applied_kind, 0) + 1
        )
        if budget is not None and budget.exhausted() is not None:
            return


def _changed_placements(
    problem: Problem,
    solution: Solution,
    move: Move,
) -> list[tuple[int, tuple[int, int]]]:
    """Return ``(event index, old placement)`` for every event a move touches."""

    changed = [(problem.event_index[move.event_id], solution.placements[problem.event_index[move.event_id]])]
    if move.other_event_id is not None and move.other_event_id in problem.event_index:
        other = problem.event_index[move.other_event_id]
        if other != changed[0][0]:
            changed.append((other, solution.placements[other]))
    return changed


# --------------------------------------------------------------------------- #
# Repair
# --------------------------------------------------------------------------- #


@dataclass
class RepairStats:
    """Bounded-repair counters for operator statistics and tests."""

    steps: int = 0
    moves: int = 0
    hv_before: int = 0
    hv_after: int = 0


def repair(
    problem: Problem,
    ctx: SolverContext,
    solution: Solution,
    occupancy: LightOccupancy,
    max_steps: int,
    rng: np.random.Generator,
    counter: EvalCounter,
    budget: Budget | None = None,
) -> RepairStats:
    """Bounded min-conflicts repair that never increases hard violations.

    The current placement is always in the candidate set, so the chosen key is
    never worse than staying put.  Because the separable static cost is bounded
    by the sum of soft weights (about 42) and ``W_H`` is 1000, a lower key can
    never hide an extra hard violation; the H10 fallback checks ``delta_total``
    explicitly.  Bounded steps keep a generation cheap, and failing repair keeps
    the child with its penalty instead of shrinking the population.
    """

    _, hv_before = current_cost(problem, solution)
    steps = 0
    moves = 0
    while steps < max_steps:
        if budget is not None and budget.exhausted() is not None:
            break
        _, hv = current_cost(problem, solution)
        if hv == 0:
            break
        conflicts = conflict_event_indices(problem, ctx, occupancy, solution)
        if not conflicts:
            break
        steps += 1
        event_idx = int(conflicts[int(rng.integers(len(conflicts)))])
        event = problem.events[event_idx]
        current = solution.placements[event_idx]
        if ctx.has_h10_rules:
            clashes = np.asarray(
                [
                    clash_count_for(problem, solution, event_idx, placement)
                    for placement in problem.domains[event.event_id]
                ],
                dtype=np.int64,
            )
        else:
            clashes = vector_clash_counts(ctx, occupancy, event_idx, exclude_current=current)
        keys = ctx.hard_weight * clashes + ctx.dom_static[event_idx]
        minimum = keys.min()
        pool = np.flatnonzero(keys == minimum)
        candidate = int(pool[int(rng.integers(len(pool)))])
        new_placement = (int(ctx.dom_start[event_idx][candidate]), int(ctx.dom_room[event_idx][candidate]))
        if new_placement == current:
            continue
        move = Move(
            "relocate",
            event.event_id,
            new_start=new_placement[0],
            new_room_idx=new_placement[1],
        )
        if ctx.has_h10_rules:
            check = delta_total(problem, solution, move)
            if not check.legal or check.new_hv > hv:
                continue
        apply_move_inplace(problem, solution, move)
        counter.add_delta()
        occupancy.apply_move(problem, event_idx, current, new_placement)
        moves += 1
        if budget is not None and budget.exhausted() is not None:
            break
    _, hv_after = current_cost(problem, solution)
    return RepairStats(steps=steps, moves=moves, hv_before=hv_before, hv_after=hv_after)


# --------------------------------------------------------------------------- #
# Diversity
# --------------------------------------------------------------------------- #


def diversity(problem: Problem, population: list[Solution]) -> float:
    """Mean normalised pairwise Hamming distance, computed from allele counts.

    For each gene the probability that two distinct individuals differ is
    ``(n^2 - sum_a c_a^2) / (n (n - 1))``; averaging over genes gives the exact
    value in O(population x events) instead of O(population^2 x events).
    """

    count = len(population)
    if count < 2:
        return 0.0
    room_count = len(problem.room_ids)
    alleles = np.asarray(
        [
            [start * room_count + room for start, room in solution.placements]
            for solution in population
        ],
        dtype=np.int64,
    )
    denominator = count * (count - 1)
    total = 0.0
    for gene in range(alleles.shape[1]):
        counts = np.bincount(alleles[:, gene])
        total += (count * count - float(np.sum(counts.astype(np.float64) ** 2))) / denominator
    return total / alleles.shape[1]


__all__ = [
    "MUTATION_KINDS",
    "RepairStats",
    "copy_elites",
    "crossover",
    "diversity",
    "elite_indices",
    "mutation_probabilities",
    "mutate",
    "pick_parents",
    "random_section_subset",
    "repair",
    "roulette_select",
    "section_block_children",
    "tournament_select",
    "uniform_children",
]
