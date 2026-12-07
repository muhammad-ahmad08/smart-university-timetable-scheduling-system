"""Shared scalar objective and diagnostic breakdown for all solvers/UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Any

from timetabler.data.schemas import DEFAULT_WEIGHTS
from timetabler.model.solution import Solution, build_cache, cache_matches

from .soft import evaluate_soft


@dataclass(frozen=True)
class CostBreakdown:
    """Full hard/soft cost decomposition for a timetable."""

    hard_violations: int
    hard_penalty: float
    soft_raw: dict[str, float]
    soft_normalized: dict[str, float]
    soft_weighted: dict[str, float]
    total: float
    per_teacher: dict[str, float]
    per_section: dict[str, float]
    hard_by_type: dict[str, int] = field(default_factory=dict)


PROFILES: dict[str, dict[str, float]] = {
    "balanced": dict(DEFAULT_WEIGHTS),
    "student_centric": {
        **dict(DEFAULT_WEIGHTS), "S1": DEFAULT_WEIGHTS["S1"] * 1.5,
        "S2": DEFAULT_WEIGHTS["S2"] * 1.5, "S5": DEFAULT_WEIGHTS["S5"] * 1.5,
        "S7": DEFAULT_WEIGHTS["S7"] * 1.5, "S3": DEFAULT_WEIGHTS["S3"] * 0.5,
        "S6": DEFAULT_WEIGHTS["S6"] * 0.5,
    },
    "faculty_centric": {
        **dict(DEFAULT_WEIGHTS), "S3": DEFAULT_WEIGHTS["S3"] * 1.5,
        "S6": DEFAULT_WEIGHTS["S6"] * 1.5, "S1": DEFAULT_WEIGHTS["S1"] * 0.5,
        "S2": DEFAULT_WEIGHTS["S2"] * 0.5, "S5": DEFAULT_WEIGHTS["S5"] * 0.5,
    },
}


def evaluate(problem, solution: Solution) -> CostBreakdown:
    """Evaluate with the one canonical hard and soft objective implementation."""

    cache = build_cache(problem, solution)
    hard_by_type = {
        "H1": int(sum(comb(int(count), 2) for count in cache.teacher_occ.flat)),
        "H2": int(sum(comb(int(count), 2) for count in cache.room_occ.flat)),
        "H4": int(sum(comb(int(count), 2) for count in cache.section_occ.flat)),
        "H10": 0,
    }
    for rule in problem.hard_rules:
        hard_by_type["H10"] += len(rule.violations(problem, list(solution.placements)))
    hard_violations = sum(hard_by_type.values())
    hard_penalty = problem.config.hard_weight * hard_violations

    raw, teacher_raw, section_raw = evaluate_soft(problem, solution)
    normalized: dict[str, float] = {}
    weighted: dict[str, float] = {}
    for key, value in raw.items():
        norm = problem.soft_norms.get(key, 0.0)
        normalized[key] = min(1.0, max(0.0, value / norm)) if norm > 0 else 0.0
        weighted[key] = normalized[key] * problem.config.weights.get(key, 0.0)

    per_teacher = {tid: 0.0 for tid in problem.teacher_ids}
    per_section = {sid: 0.0 for sid in problem.section_ids}
    for tid in per_teacher:
        per_teacher[tid] += problem.config.hard_weight * _hard_incidents_for(problem, cache.teacher_occ, tid, "teacher")
        for term in ("S2", "S3", "S6"):
            denominator = problem.soft_norms.get(term, 0.0)
            per_teacher[tid] += (teacher_raw.get(tid, {}).get(term, 0.0) / denominator * problem.config.weights.get(term, 0.0)) if denominator else 0.0
    for sid in per_section:
        per_section[sid] += problem.config.hard_weight * _hard_incidents_for(problem, cache.section_occ, sid, "section")
        for term in ("S1", "S2", "S5", "S10"):
            denominator = problem.soft_norms.get(term, 0.0)
            per_section[sid] += (section_raw.get(sid, {}).get(term, 0.0) / denominator * problem.config.weights.get(term, 0.0)) if denominator else 0.0
    # S2 attribution sums exactly to its global term; other terms are intentionally not attributed.
    total = hard_penalty + sum(weighted.values())
    result = CostBreakdown(hard_violations, hard_penalty, raw, normalized, weighted, total, per_teacher, per_section, hard_by_type)
    cache.breakdown = result
    solution._cache = cache
    return result


def current_cost(problem, solution: Solution) -> tuple[float, int]:
    """Return ``(total, hard_violations)`` from the solution cache in O(1).

    GA mutation and repair move the solution in place and then need its cost
    immediately.  Recomputing the full objective there would dominate the run,
    so solvers read the breakdown that ``apply_move_inplace`` stored.  If the
    cache is missing or stale we fall back to a full ``evaluate``; the result is
    therefore always identical to ``evaluate(...).total/.hard_violations``.
    """

    cache = solution._cache
    if cache_matches(problem, solution, cache) and isinstance(cache.breakdown, CostBreakdown):
        return cache.breakdown.total, cache.breakdown.hard_violations
    breakdown = evaluate(problem, solution)
    return breakdown.total, breakdown.hard_violations


def _hard_incidents_for(problem, occupancy, entity_id: str, kind: str) -> int:
    """Count pair incidents on the selected teacher or section occupancy row."""

    if kind == "teacher":
        index = problem.teacher_index[entity_id]
    else:
        index = problem.section_index[entity_id]
    return int(sum(comb(int(count), 2) for count in occupancy[index]))
