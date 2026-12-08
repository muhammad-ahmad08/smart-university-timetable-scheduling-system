"""Minimal-perturbation repair engine and result schema."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from time import perf_counter
from typing import Any, Literal, Sequence

from timetabler.constraints import CostBreakdown, conflict_events, evaluate
from timetabler.data import Dataset, ValidationIssue
from timetabler.model import (
    DomainExplanation,
    EmptyDomainError,
    Move,
    Placement,
    Problem,
    Solution,
    VerificationReport,
    build_problem,
    explain_domain,
    verify,
)
from timetabler.solvers import (
    LightOccupancy,
    build_context,
    solve_from as solve_ga_from,
    solve_sa,
    solve_sa_from,
    vector_clash_counts,
)

from .disruption import (
    Disruption,
    apply_disruption,
    precheck,
    preview_disruption,
)
from .levels import LevelOutcome, level1_reinsert, level2_eject, level3_search
from .perturbation import RepairPenalty, event_delta, related_neighbourhood
from .versions import EventChange, diff_rows, diff_solutions

RepairStatus = Literal["repaired", "partial", "impossible", "no_op"]

DEFAULT_PARAMS: dict[str, Any] = {
    "lambda_perturbation": 20.0,
    "max_level": 3,
    "level1_passes": 2,
    "ejection_depth": 2,
    "ejection_candidates": 10,
    "max_blockers": 2,
    "level2_time_cap_s": 2.0,
    "neighbourhood_days": 1,
    "neighbourhood_cap": 80,
    "level3_max_evaluations": 2500,
    "level3_time_cap_s": 2.0,
    "level3_sa_params": {
        "t0_accept": 0.5,
        "conflict_bias_q": 0.7,
        "max_reheats": 0,
        "stagnation_steps": None,
    },
    "time_cap_s": 10.0,
}


def _as_float(name: str, value: Any, minimum: float = 0.0, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if value < minimum or (value == minimum and not allow_zero):
        raise ValueError(f"{name} must be {'>=' if allow_zero else '>'} {minimum}")
    return value


def _as_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(value)


def resolve_repair_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Fill defaults, validate ranges and reject unknown repair keys."""

    supplied = {} if params is None else dict(params)
    unknown = sorted(set(supplied).difference(DEFAULT_PARAMS))
    if unknown:
        raise ValueError(f"unknown repair parameter(s): {', '.join(unknown)}")
    resolved = deepcopy(DEFAULT_PARAMS)
    resolved.update(supplied)

    resolved["lambda_perturbation"] = _as_float(
        "lambda_perturbation", resolved["lambda_perturbation"]
    )
    resolved["max_level"] = _as_int("max_level", resolved["max_level"], 1)
    if resolved["max_level"] > 3:
        raise ValueError("max_level must be 1, 2 or 3")
    resolved["level1_passes"] = _as_int("level1_passes", resolved["level1_passes"], 1)
    resolved["ejection_depth"] = _as_int("ejection_depth", resolved["ejection_depth"], 1)
    resolved["ejection_candidates"] = _as_int(
        "ejection_candidates", resolved["ejection_candidates"], 1
    )
    resolved["max_blockers"] = _as_int("max_blockers", resolved["max_blockers"], 0)
    resolved["level2_time_cap_s"] = _as_float(
        "level2_time_cap_s", resolved["level2_time_cap_s"], 0.0, allow_zero=False
    )
    resolved["neighbourhood_days"] = _as_int(
        "neighbourhood_days", resolved["neighbourhood_days"], 0
    )
    resolved["neighbourhood_cap"] = _as_int(
        "neighbourhood_cap", resolved["neighbourhood_cap"], 0
    )
    resolved["level3_max_evaluations"] = _as_int(
        "level3_max_evaluations", resolved["level3_max_evaluations"], 1
    )
    resolved["level3_time_cap_s"] = _as_float(
        "level3_time_cap_s", resolved["level3_time_cap_s"], 0.0, allow_zero=False
    )
    if not isinstance(resolved["level3_sa_params"], dict):
        raise ValueError("level3_sa_params must be a dictionary")
    resolved["level3_sa_params"] = deepcopy(resolved["level3_sa_params"])
    resolved["time_cap_s"] = _as_float(
        "time_cap_s", resolved["time_cap_s"], 0.0, allow_zero=False
    )
    return resolved


@dataclass(frozen=True)
class UnplaceableEvent:
    """An event repair could not make conflict-free, with why."""

    event_id: str
    reason: str
    explanation: DomainExplanation | None


@dataclass
class RepairResult:
    """Complete repair outcome consumed by the GUI and E9 experiments."""

    status: RepairStatus
    disruption: Disruption
    baseline_solution: Solution
    new_problem: Problem | None
    solution: Solution | None
    affected_events: tuple[str, ...]
    changes: list[EventChange]
    moved_count: int
    neighbourhood_size: int
    moved_fraction: float
    perturbation: float
    cost_before: CostBreakdown
    cost_after: CostBreakdown | None
    soft_before: float
    soft_after: float | None
    delta_soft: float | None
    repair_cost: float | None
    level_reached: Literal[0, 1, 2, 3]
    unplaceable: list[UnplaceableEvent]
    issues: list[ValidationIssue]
    verification: VerificationReport | None
    feasible: bool
    runtime_s: float
    params: dict[str, Any]
    seed: int
    evaluations: int
    full_evaluations: int
    delta_evaluations: int
    deterministic: bool
    warnings: list[str]
    suggested_action: str | None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe summary without raw placement tuples."""

        payload: dict[str, Any] = {
            "status": self.status,
            "disruption": _json_safe(asdict(self.disruption)),
            "affected_events": list(self.affected_events),
            "changes": _json_safe(diff_rows(self.changes)),
            "moved_count": int(self.moved_count),
            "neighbourhood_size": int(self.neighbourhood_size),
            "moved_fraction": float(self.moved_fraction),
            "perturbation": float(self.perturbation),
            "cost_before": _cost_dict(self.cost_before),
            "cost_after": _cost_dict(self.cost_after) if self.cost_after is not None else None,
            "soft_before": float(self.soft_before),
            "soft_after": None if self.soft_after is None else float(self.soft_after),
            "delta_soft": None if self.delta_soft is None else float(self.delta_soft),
            "repair_cost": None if self.repair_cost is None else float(self.repair_cost),
            "level_reached": int(self.level_reached),
            "unplaceable": [
                {
                    "event_id": item.event_id,
                    "reason": item.reason,
                    "explanation": (
                        _json_safe(asdict(item.explanation))
                        if item.explanation is not None
                        else None
                    ),
                }
                for item in self.unplaceable
            ],
            "issues": [_json_safe(issue.model_dump()) for issue in self.issues],
            "verification": (
                {
                    "hard_violations": int(self.verification.hard_violations),
                    "is_feasible": bool(self.verification.is_feasible),
                    "violation_count": len(self.verification.violations),
                }
                if self.verification is not None
                else None
            ),
            "feasible": bool(self.feasible),
            "runtime_s": float(self.runtime_s),
            "params": _json_safe(self.params),
            "seed": int(self.seed),
            "evaluations": int(self.evaluations),
            "full_evaluations": int(self.full_evaluations),
            "delta_evaluations": int(self.delta_evaluations),
            "deterministic": bool(self.deterministic),
            "warnings": list(self.warnings),
            "suggested_action": self.suggested_action,
            "stats": _json_safe(self.stats),
        }
        return payload


@dataclass
class _Prepared:
    new_dataset: Dataset
    new_problem: Problem | None
    affected: list[int]
    issues: list[ValidationIssue]
    explanations: list[DomainExplanation]


@dataclass
class _State:
    placements: list[Placement]
    breakdown: CostBreakdown
    perturbation: int
    repair_cost: float
    level: int


def _cost_dict(cost: CostBreakdown) -> dict[str, Any]:
    return {
        "hard_violations": int(cost.hard_violations),
        "hard_penalty": float(cost.hard_penalty),
        "total": float(cost.total),
        "soft_raw": {key: float(value) for key, value in cost.soft_raw.items()},
        "soft_normalized": {key: float(value) for key, value in cost.soft_normalized.items()},
        "soft_weighted": {key: float(value) for key, value in cost.soft_weighted.items()},
        "hard_by_type": {key: int(value) for key, value in cost.hard_by_type.items()},
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            return value
    return value


def _soft_total(cost: CostBreakdown) -> float:
    return float(cost.total - cost.hard_penalty)


def _raw_perturbation(
    problem: Problem,
    baseline_placements: Sequence[Placement],
    placements: Sequence[Placement],
) -> int:
    return int(
        sum(
            event_delta(problem, index, baseline_placements[index], placements[index])
            for index in range(len(problem.events))
        )
    )


def _prepare_new_problem(
    problem: Problem,
    baseline_placements: Sequence[Placement],
    disruption: Disruption,
) -> _Prepared:
    new_dataset = apply_disruption(problem.dataset, disruption)
    issues = precheck(problem.dataset, new_dataset)
    if issues:
        return _Prepared(new_dataset, None, [], issues, [])
    try:
        new_problem = build_problem(new_dataset, hard_rules=problem.hard_rules)
    except EmptyDomainError as error:
        return _Prepared(new_dataset, None, [], [], error.explanations)
    affected = [
        index
        for index in range(len(new_problem.events))
        if tuple(baseline_placements[index]) not in new_problem.domain_sets[index]
    ]
    return _Prepared(new_dataset, new_problem, affected, [], [])


def _provisional_solution(
    problem: Problem,
    baseline_placements: Sequence[Placement],
    affected: Sequence[int],
) -> Solution:
    """Give directly hit events legal temporary placements for a valid cache.

    Non-affected events keep their baseline placement.  Each affected event then
    takes the in-domain candidate with the fewest hard clashes and lowest static
    soft cost against the non-affected timetable.  The perturbation baseline
    stays the original placement, so this step never makes the repair look
    smaller than it is.
    """

    affected_set = set(int(index) for index in affected)
    context = build_context(problem)
    occupancy = LightOccupancy.empty(problem)
    placements = [tuple(placement) for placement in baseline_placements]
    for index, event in enumerate(problem.events):
        if index not in affected_set:
            occupancy.add(problem, index, placements[index])
    order = sorted(
        affected_set,
        key=lambda index: (
            len(problem.domains[problem.events[index].event_id]),
            problem.events[index].event_id,
        ),
    )
    for index in order:
        event = problem.events[index]
        domain = problem.domains[event.event_id]
        clashes = vector_clash_counts(context, occupancy, index)
        scores = context.hard_weight * clashes + context.dom_static[index]
        best = min(
            range(len(domain)),
            key=lambda candidate: (
                float(scores[candidate]),
                int(domain[candidate][0]),
                int(domain[candidate][1]),
            ),
        )
        placements[index] = tuple(domain[best])
        occupancy.add(problem, index, placements[index])
    return Solution(placements)


def _impossible_result(
    *,
    problem: Problem,
    baseline: Solution,
    disruption: Disruption,
    params: dict[str, Any],
    seed: int,
    cost_before: CostBreakdown,
    started: float,
    issues: list[ValidationIssue],
    explanations: list[DomainExplanation],
    stage: str,
) -> RepairResult:
    preview = preview_disruption(problem, baseline, disruption)
    explanation_by_event = {item.event_id: item for item in explanations}
    unplaceable = [
        UnplaceableEvent(
            event_id=event_id,
            reason="no legal placement remains after the disruption",
            explanation=explanation_by_event.get(event_id),
        )
        for event_id in preview.affected_events
    ]
    affected_ids = preview.affected_events
    affected_indices = [problem.event_index[event_id] for event_id in affected_ids]
    neighbourhood = related_neighbourhood(
        problem, baseline, affected_indices, days=int(params["neighbourhood_days"])
    )
    neighbourhood_size = len(affected_indices) + len(neighbourhood)
    return RepairResult(
        status="impossible",
        disruption=disruption,
        baseline_solution=baseline,
        new_problem=None,
        solution=None,
        affected_events=affected_ids,
        changes=[],
        moved_count=0,
        neighbourhood_size=neighbourhood_size,
        moved_fraction=0.0,
        perturbation=0.0,
        cost_before=cost_before,
        cost_after=None,
        soft_before=_soft_total(cost_before),
        soft_after=None,
        delta_soft=None,
        repair_cost=None,
        level_reached=0,
        unplaceable=unplaceable,
        issues=issues,
        verification=None,
        feasible=False,
        runtime_s=perf_counter() - started,
        params=params,
        seed=int(seed),
        evaluations=0,
        full_evaluations=0,
        delta_evaluations=0,
        deterministic=True,
        warnings=[],
        suggested_action=None,
        stats={"stage": stage},
    )


def _measure(
    problem: Problem,
    solution: Solution,
    baseline_placements: Sequence[Placement],
    lam: float,
    level: int,
) -> _State:
    breakdown = evaluate(problem, solution)
    perturbation = _raw_perturbation(problem, baseline_placements, solution.placements)
    return _State(
        placements=list(solution.placements),
        breakdown=breakdown,
        perturbation=perturbation,
        repair_cost=float(breakdown.total + lam * perturbation),
        level=level,
    )


def _is_better(candidate: _State, best: _State | None) -> bool:
    if best is None:
        return True
    return (candidate.breakdown.hard_violations, candidate.repair_cost) < (
        best.breakdown.hard_violations,
        best.repair_cost,
    )


def _annotate_changes(
    changes: list[EventChange],
    assignments: dict[str, tuple[int, str]],
    fallback_level: int,
    fallback_reason: str = "directly_hit",
) -> list[EventChange]:
    annotated: list[EventChange] = []
    for change in changes:
        level, reason = assignments.get(
            change.event_id, (fallback_level, fallback_reason)
        )
        annotated.append(
            replace(
                change,
                level=level,  # type: ignore[arg-type]
                reason=reason,  # type: ignore[arg-type]
            )
        )
    return sorted(annotated, key=lambda item: item.event_id)


def _finalize_result(
    *,
    problem: Problem,
    baseline: Solution,
    new_problem: Problem,
    final_solution: Solution,
    disruption: Disruption,
    params: dict[str, Any],
    seed: int,
    started: float,
    cost_before: CostBreakdown,
    affected_ids: tuple[str, ...],
    neighbourhood_size: int,
    assignments: dict[str, tuple[int, str]],
    level_reached: int,
    fallback_level: int,
    fallback_reason: str,
    full_evaluations: int,
    delta_evaluations: int,
    deterministic: bool,
    stats: dict[str, Any],
    status_override: RepairStatus | None = None,
) -> RepairResult:
    """Shared finalisation so repair and full_resolve report comparable fields."""

    final_breakdown = evaluate(new_problem, final_solution)
    full_evaluations += 1
    verification = verify(new_problem, final_solution)
    changes = _annotate_changes(
        diff_solutions(problem, baseline, new_problem, final_solution),
        assignments,
        fallback_level=fallback_level,
        fallback_reason=fallback_reason,
    )
    perturbation = int(sum(change.delta for change in changes))
    lam = float(params.get("lambda_perturbation", DEFAULT_PARAMS["lambda_perturbation"]))
    repair_cost = float(final_breakdown.total + lam * perturbation)
    status: RepairStatus = status_override or (
        "repaired" if final_breakdown.hard_violations == 0 else "partial"
    )

    unplaceable: list[UnplaceableEvent] = []
    if status == "partial":
        for index in conflict_events(new_problem, final_solution):
            event = new_problem.events[index]
            explanation = (
                explain_domain(new_problem, event.event_id)
                if not new_problem.domains[event.event_id]
                else None
            )
            unplaceable.append(
                UnplaceableEvent(
                    event_id=event.event_id,
                    reason="still involved in a hard violation after the last permitted level",
                    explanation=explanation,
                )
            )

    warnings: list[str] = []
    if any(reason == "neighbourhood_reopt" for _, reason in assignments.values()):
        warnings.append(
            "Level 3 used: "
            f"{sum(reason == 'neighbourhood_reopt' for _, reason in assignments.values())} "
            "events outside the directly affected set moved"
        )

    return RepairResult(
        status=status,
        disruption=disruption,
        baseline_solution=baseline,
        new_problem=new_problem,
        solution=final_solution,
        affected_events=affected_ids,
        changes=changes,
        moved_count=len(changes),
        neighbourhood_size=neighbourhood_size,
        moved_fraction=(
            len(changes) / neighbourhood_size if neighbourhood_size else 0.0
        ),
        perturbation=float(perturbation),
        cost_before=cost_before,
        cost_after=final_breakdown,
        soft_before=_soft_total(cost_before),
        soft_after=_soft_total(final_breakdown),
        delta_soft=_soft_total(final_breakdown) - _soft_total(cost_before),
        repair_cost=repair_cost,
        level_reached=level_reached,  # type: ignore[arg-type]
        unplaceable=unplaceable,
        issues=[],
        verification=verification,
        feasible=verification.is_feasible,
        runtime_s=perf_counter() - started,
        params=params,
        seed=int(seed),
        evaluations=full_evaluations + delta_evaluations,
        full_evaluations=full_evaluations,
        delta_evaluations=delta_evaluations,
        deterministic=deterministic,
        warnings=warnings,
        suggested_action="full_resolve" if status == "partial" else None,
        stats=stats,
    )


def repair(
    problem: Problem,
    solution: Solution,
    disruption: Disruption,
    params: dict[str, Any] | None = None,
    seed: int = 0,
) -> RepairResult:
    """Repair a timetable after a disruption with minimal visible change."""

    started = perf_counter()
    resolved = resolve_repair_params(params)
    lam = float(resolved["lambda_perturbation"])
    baseline = solution.clone()
    baseline_placements = list(baseline.placements)
    cost_before = evaluate(problem, baseline)
    full_evaluations = 1
    delta_evaluations = 0

    prepared = _prepare_new_problem(problem, baseline_placements, disruption)
    if prepared.new_problem is None:
        stage = "precheck" if prepared.issues else "empty_domain"
        return _impossible_result(
            problem=problem,
            baseline=baseline,
            disruption=disruption,
            params=resolved,
            seed=seed,
            cost_before=cost_before,
            started=started,
            issues=prepared.issues,
            explanations=prepared.explanations,
            stage=stage,
        )

    new_problem = prepared.new_problem
    affected = prepared.affected
    affected_ids = tuple(sorted(new_problem.events[index].event_id for index in affected))
    related = related_neighbourhood(
        problem,
        baseline,
        affected,
        days=int(resolved["neighbourhood_days"]),
    )
    neighbourhood_size = len(affected) + len(related)

    if not affected:
        final_solution = Solution(list(baseline_placements))
        breakdown = evaluate(new_problem, final_solution)
        verification = verify(new_problem, final_solution)
        return RepairResult(
            status="no_op",
            disruption=disruption,
            baseline_solution=baseline,
            new_problem=new_problem,
            solution=final_solution,
            affected_events=affected_ids,
            changes=[],
            moved_count=0,
            neighbourhood_size=neighbourhood_size,
            moved_fraction=0.0,
            perturbation=0.0,
            cost_before=cost_before,
            cost_after=breakdown,
            soft_before=_soft_total(cost_before),
            soft_after=_soft_total(breakdown),
            delta_soft=_soft_total(breakdown) - _soft_total(cost_before),
            repair_cost=float(breakdown.total),
            level_reached=0,
            unplaceable=[],
            issues=[],
            verification=verification,
            feasible=verification.is_feasible,
            runtime_s=perf_counter() - started,
            params=resolved,
            seed=int(seed),
            evaluations=full_evaluations + 1,
            full_evaluations=full_evaluations + 1,
            delta_evaluations=0,
            deterministic=True,
            warnings=[],
            suggested_action=None,
            stats={"stage": "no_op"},
        )

    working = _provisional_solution(new_problem, baseline_placements, affected)
    initial = _measure(new_problem, working, baseline_placements, lam, level=1)
    full_evaluations += 1
    best = initial
    assignments: dict[str, tuple[int, str]] = {}
    stats: dict[str, Any] = {"levels": {}, "time_cap_fired": False}
    deterministic = True

    def run_level(level: int, runner) -> None:
        nonlocal working, best, full_evaluations, delta_evaluations, deterministic
        if level > int(resolved["max_level"]):
            return
        penalty = RepairPenalty(
            new_problem, baseline_placements, lam, working.placements
        )
        outcome: LevelOutcome = runner(penalty)
        assignments.update(outcome.changed)
        delta_evaluations += outcome.delta_evaluations
        full_evaluations += outcome.full_evaluations
        state = _measure(new_problem, working, baseline_placements, lam, level=level)
        full_evaluations += 1
        stats["levels"][str(level)] = {
            **outcome.stats,
            "hv_after": int(state.breakdown.hard_violations),
            "repair_cost_after": float(state.repair_cost),
        }
        if _is_better(state, best):
            best = state
        # The next level starts from the best state so it can never regress.
        working = Solution(list(best.placements))
        if outcome.stats.get("time_cap_fired") or outcome.stats.get("timed_out"):
            deterministic = False
            stats["time_cap_fired"] = True
        if perf_counter() - started > float(resolved["time_cap_s"]):
            deterministic = False
            stats["time_cap_fired"] = True

    run_level(
        1,
        lambda penalty: level1_reinsert(
            new_problem,
            working,
            affected,
            baseline_placements,
            penalty,
            passes=int(resolved["level1_passes"]),
        ),
    )
    if best.breakdown.hard_violations > 0 and not stats["time_cap_fired"]:
        run_level(
            2,
            lambda penalty: level2_eject(
                new_problem,
                working,
                affected,
                baseline_placements,
                penalty,
                depth=int(resolved["ejection_depth"]),
                candidates=int(resolved["ejection_candidates"]),
                max_blockers=int(resolved["max_blockers"]),
                time_cap_s=float(resolved["level2_time_cap_s"]),
                start_time=started,
            ),
        )
    if best.breakdown.hard_violations > 0 and not stats["time_cap_fired"]:
        run_level(
            3,
            lambda penalty: level3_search(
                new_problem,
                working,
                affected,
                baseline_placements,
                penalty,
                params={
                    "level3_sa_params": deepcopy(resolved["level3_sa_params"]),
                    "level3_max_evaluations": int(resolved["level3_max_evaluations"]),
                    "level3_time_cap_s": float(resolved["level3_time_cap_s"]),
                    "neighbourhood_days": int(resolved["neighbourhood_days"]),
                    "neighbourhood_cap": int(resolved["neighbourhood_cap"]),
                },
                seed=int(seed),
            ),
        )

    return _finalize_result(
        problem=problem,
        baseline=baseline,
        new_problem=new_problem,
        final_solution=Solution(list(best.placements)),
        disruption=disruption,
        params=resolved,
        seed=seed,
        started=started,
        cost_before=cost_before,
        affected_ids=affected_ids,
        neighbourhood_size=neighbourhood_size,
        assignments=assignments,
        level_reached=int(best.level),
        fallback_level=int(best.level),
        fallback_reason="directly_hit",
        full_evaluations=full_evaluations,
        delta_evaluations=delta_evaluations,
        deterministic=deterministic,
        stats=stats,
    )


def full_resolve(
    problem: Problem,
    baseline_solution: Solution,
    disruption: Disruption,
    algorithm: Literal["sa", "ga"] = "sa",
    params: dict[str, Any] | None = None,
    seed: int = 0,
    warm_start: bool = True,
) -> RepairResult:
    """Solve the whole post-disruption problem as the E9 baseline.

    This deliberately avoids the minimal-change machinery: it exists to answer
    "what would a global re-solve cost?" while reusing the same disruption,
    pre-check, verification, diff and result assembly as :func:`repair`.  Warm
    start uses the same provisional placement as repair and is the fairer
    comparison; cold start is the report's from-scratch baseline.
    """

    if algorithm not in {"sa", "ga"}:
        raise ValueError("algorithm must be 'sa' or 'ga'")
    started = perf_counter()
    baseline = baseline_solution.clone()
    baseline_placements = list(baseline.placements)
    cost_before = evaluate(problem, baseline)
    full_evaluations = 1
    solver_params = deepcopy(params or {})
    lam = float(DEFAULT_PARAMS["lambda_perturbation"])

    prepared = _prepare_new_problem(problem, baseline_placements, disruption)
    if prepared.new_problem is None:
        stage = "precheck" if prepared.issues else "empty_domain"
        return _impossible_result(
            problem=problem,
            baseline=baseline,
            disruption=disruption,
            params=solver_params,
            seed=seed,
            cost_before=cost_before,
            started=started,
            issues=prepared.issues,
            explanations=prepared.explanations,
            stage=stage,
        )

    new_problem = prepared.new_problem
    affected = prepared.affected
    affected_ids = tuple(sorted(new_problem.events[index].event_id for index in affected))
    related = related_neighbourhood(
        problem,
        baseline,
        affected,
        days=int(DEFAULT_PARAMS["neighbourhood_days"]),
    )
    neighbourhood_size = len(affected) + len(related)
    provisional = _provisional_solution(new_problem, baseline_placements, affected)
    provisional_state = _measure(
        new_problem, provisional, baseline_placements, lam, level=0
    )
    full_evaluations += 1

    if warm_start:
        if algorithm == "sa":
            solver_result = solve_sa_from(
                new_problem,
                solver_params,
                int(seed),
                initial_solution=provisional,
            )
        else:
            solver_result = solve_ga_from(
                new_problem,
                solver_params,
                int(seed),
                initial_population=[provisional],
            )
        strategy = f"full_resolve_warm"
    else:
        if algorithm == "sa":
            solver_result = solve_sa(new_problem, solver_params, int(seed))
        else:
            solver_result = solve_ga_from(
                new_problem, solver_params, int(seed)
            )
        strategy = f"full_resolve_cold"

    assignments = {event_id: (1, "directly_hit") for event_id in affected_ids}
    stats = {
        "stage": "full_resolve",
        "strategy": strategy,
        "algorithm": algorithm,
        "provisional_hv": int(provisional_state.breakdown.hard_violations),
        "provisional_cost": float(provisional_state.breakdown.total),
        "warm_start_initial_cost": (
            float(provisional_state.breakdown.total) if warm_start else None
        ),
        "solver_stop_reason": solver_result.stop_reason,
        "solver_evaluations": int(solver_result.evaluations),
        "solver_full_evaluations": int(solver_result.full_evaluations),
        "solver_delta_evaluations": int(solver_result.delta_evaluations),
        "solver_runtime_s": float(solver_result.runtime_s),
        "solver_feasible": bool(solver_result.feasible),
        "solver_hv": int(solver_result.best_cost.hard_violations),
    }
    return _finalize_result(
        problem=problem,
        baseline=baseline,
        new_problem=new_problem,
        final_solution=solver_result.best_solution,
        disruption=disruption,
        params=solver_result.params,
        seed=seed,
        started=started,
        cost_before=cost_before,
        affected_ids=affected_ids,
        neighbourhood_size=neighbourhood_size,
        assignments=assignments,
        level_reached=0,
        fallback_level=3,
        fallback_reason="neighbourhood_reopt",
        full_evaluations=full_evaluations + int(solver_result.full_evaluations),
        delta_evaluations=int(solver_result.delta_evaluations),
        deterministic=bool(solver_result.deterministic),
        stats=stats,
    )


__all__ = [
    "DEFAULT_PARAMS",
    "RepairResult",
    "UnplaceableEvent",
    "full_resolve",
    "repair",
    "resolve_repair_params",
]
