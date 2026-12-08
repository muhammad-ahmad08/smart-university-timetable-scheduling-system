"""Spec 5 repair tests: disruption, perturbation, levels, versions and diff."""

from __future__ import annotations

import csv
import io
import statistics
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from timetabler.constraints import evaluate, sample_legal_move
from timetabler.data import (
    Course,
    Dataset,
    Offering,
    Room,
    Section,
    Teacher,
    TimetableConfig,
    validate_dataset,
)
from timetabler.model import Solution, apply_move_inplace, build_cache, build_problem, verify
from timetabler.repair.levels import LevelOutcome, level2_eject, level3_search
from timetabler.repair import (
    DEFAULT_PARAMS,
    DIFF_COLUMNS,
    RepairPenalty,
    VersionStore,
    apply_disruption,
    diff_rows,
    diff_solutions,
    diff_to_csv,
    event_delta,
    full_resolve,
    precheck,
    preview_disruption,
    random_disruption,
    related_neighbourhood,
    repair,
    resolve_repair_params,
    room_closed,
    teacher_unavailable,
    unlock_neighbourhood,
)

MOVABLE_KINDS = ("relocate", "swap", "room", "day", "lab_swap")


def _valid_solution(problem) -> Solution:
    starts = {
        "O-A-S1": (0, problem.room_index["R-A"]),
        "O-B-S1": (1, problem.room_index["R-B"]),
        "O-L-S1": (6, problem.room_index["LAB"]),
        "O-L2-S1": (12, problem.room_index["LAB"]),
    }
    return Solution([starts[event.event_id] for event in problem.events])


def test_disruption_constructors_resolve_exact_slots(tiny_dataset) -> None:
    teacher = teacher_unavailable(tiny_dataset, "T-A", days=["Mon"])
    assert teacher.slots == (0, 1, 2, 3, 4, 5)
    assert teacher.kind == "teacher_unavailable"

    periods = teacher_unavailable(tiny_dataset, "T-A", periods=[1, 3])
    assert periods.slots == (1, 3, 7, 9, 13, 15, 19, 21, 25, 27)

    both = teacher_unavailable(tiny_dataset, "T-A", days=["Tue"], periods=[0, 2])
    assert both.slots == (6, 8)

    week = teacher_unavailable(tiny_dataset, "T-A", whole_week=True)
    assert week.slots == tuple(range(tiny_dataset.config.total_slots))

    room = room_closed(tiny_dataset, "R-A", days=["Mon"], periods=[0])
    assert room.slots == (0,)
    assert room.kind == "room_closed"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"days": ["Funday"]},
        {"periods": [99]},
        {"periods": [-1]},
        {},
    ],
)
def test_disruption_constructors_reject_bad_selectors(tiny_dataset, kwargs) -> None:
    with pytest.raises(ValueError):
        teacher_unavailable(tiny_dataset, "T-A", **kwargs)
    with pytest.raises(ValueError):
        room_closed(tiny_dataset, "R-A", **kwargs)


def test_disruption_constructors_reject_unknown_entities(tiny_dataset) -> None:
    with pytest.raises(ValueError):
        teacher_unavailable(tiny_dataset, "NOPE", whole_week=True)
    with pytest.raises(ValueError):
        room_closed(tiny_dataset, "NOPE", whole_week=True)


def test_apply_disruption_is_pure_and_idempotent(tiny_dataset) -> None:
    original_availability = dict(tiny_dataset.availability)
    original_rooms = dict(tiny_dataset.rooms)
    original_room_closed = list(tiny_dataset.rooms["R-A"].closed_slots)

    teacher = teacher_unavailable(tiny_dataset, "T-A", days=["Mon"], periods=[0])
    changed = apply_disruption(tiny_dataset, teacher)
    assert changed is not tiny_dataset
    assert changed.availability[("T-A", 0)] == "blocked"
    assert tiny_dataset.availability[("T-A", 0)] == "available"
    assert dict(tiny_dataset.availability) == original_availability
    assert apply_disruption(changed, teacher) == changed

    closure = room_closed(tiny_dataset, "R-A", days=["Mon"], periods=[0, 5])
    closed = apply_disruption(tiny_dataset, closure)
    assert closed.rooms["R-A"].closed_slots == [0, 5]
    assert tiny_dataset.rooms["R-A"].closed_slots == original_room_closed
    assert dict(tiny_dataset.rooms) == original_rooms
    assert apply_disruption(closed, closure) == closed


def test_preview_equals_rebuilt_affected_set_and_verify_flags(tiny_dataset, tiny_problem) -> None:
    solution = _valid_solution(tiny_problem)

    for disruption in (
        teacher_unavailable(tiny_dataset, "T-A", days=["Mon"], periods=[0]),
        room_closed(tiny_dataset, "R-A", days=["Mon"], periods=[0]),
    ):
        preview = preview_disruption(tiny_problem, solution, disruption)
        new_dataset = apply_disruption(tiny_dataset, disruption)
        new_problem = build_problem(new_dataset)
        affected = {
            event.event_id
            for index, event in enumerate(new_problem.events)
            if solution.placements[index] not in new_problem.domain_sets[index]
        }
        assert set(preview.affected_events) == affected
        assert preview.count == len(affected)

        report = verify(new_problem, solution)
        flagged = {
            event_id
            for violation in report.violations
            for event_id in violation.event_ids
            if violation.constraint_id in {"H3", "H6"}
        }
        assert affected == flagged


def test_rebuilt_problem_keeps_event_order_and_only_shrinks_domains(tiny_dataset) -> None:
    teacher = teacher_unavailable(tiny_dataset, "T-A", days=["Mon"], periods=[0])
    new_problem = build_problem(apply_disruption(tiny_dataset, teacher))
    old_problem = build_problem(tiny_dataset)
    assert [event.event_id for event in new_problem.events] == [
        event.event_id for event in old_problem.events
    ]
    for event in old_problem.events:
        assert new_problem.domain_sets[new_problem.event_index[event.event_id]] <= old_problem.domain_sets[
            old_problem.event_index[event.event_id]
        ]
    assert all(
        placement not in new_problem.domain_sets[new_problem.event_index["O-A-S1"]]
        for placement in {(0, new_problem.room_index["R-A"]), (0, new_problem.room_index["R-B"])}
    )
    # An unrelated lab event has an unchanged domain.
    assert new_problem.domains["O-L-S1"] == old_problem.domains["O-L-S1"]

    closure = room_closed(tiny_dataset, "R-A", whole_week=True)
    closed_problem = build_problem(apply_disruption(tiny_dataset, closure))
    closed_room = closed_problem.room_index["R-A"]
    assert all(
        room_idx != closed_room
        for event in closed_problem.events
        for _, room_idx in closed_problem.domains[event.event_id]
    )


def test_precheck_reports_new_teacher_overload(tiny_dataset) -> None:
    disruption = teacher_unavailable(tiny_dataset, "T-A", whole_week=True)
    new_dataset = apply_disruption(tiny_dataset, disruption)
    issues = precheck(tiny_dataset, new_dataset)
    assert any(
        issue.level == "ERROR"
        and issue.code == "E_TEACHER_OVERLOAD"
        and issue.entity_id == "T-A"
        for issue in issues
    )
    assert validate_dataset(tiny_dataset).error_count == 0


def test_level1_repairs_directly_hit_event_only(tiny_dataset, tiny_problem) -> None:
    baseline = _valid_solution(tiny_problem)
    disruption = teacher_unavailable(tiny_dataset, "T-A", days=["Mon"], periods=[0])
    result = repair(
        tiny_problem,
        baseline,
        disruption,
        params={"max_level": 1},
        seed=0,
    )
    assert result.status == "repaired"
    assert result.level_reached == 1
    assert result.feasible
    assert result.verification is not None and result.verification.hard_violations == 0
    assert result.affected_events == ("O-A-S1",)
    assert [change.event_id for change in result.changes] == ["O-A-S1"]
    assert result.changes[0].level == 1
    assert result.changes[0].reason == "directly_hit"
    assert result.moved_count == 1
    assert baseline.placements[0] == (0, tiny_problem.room_index["R-A"])

    fresh = evaluate(result.new_problem, result.solution)
    assert result.cost_after.total == pytest.approx(fresh.total, abs=1e-9)
    assert result.repair_cost == pytest.approx(
        result.cost_after.total
        + result.params["lambda_perturbation"] * result.perturbation,
        abs=1e-9,
    )
    assert result.delta_soft == pytest.approx(
        result.soft_after - result.soft_before, abs=1e-9
    )
    oracle = diff_solutions(tiny_problem, baseline, result.new_problem, result.solution)
    assert [
        (change.event_id, change.old, change.new, change.kind, change.delta)
        for change in result.changes
    ] == [
        (change.event_id, change.old, change.new, change.kind, change.delta)
        for change in oracle
    ]
    assert result.to_dict()["status"] == "repaired"


def _ejection_scenario(tiny_problem, *, blocker_can_move: bool):
    room_a = tiny_problem.room_index["R-A"]
    room_b = tiny_problem.room_index["R-B"]
    domains = dict(tiny_problem.domains)
    domains["O-B-S1"] = ((0, room_b), (1, room_a))
    if not blocker_can_move:
        domains["O-A-S1"] = ((0, room_a),)
        domains["O-L-S1"] = ((1, room_a),)
    domain_sets = tuple(frozenset(domains[event.event_id]) for event in tiny_problem.events)
    problem = replace(tiny_problem, domains=domains, domain_sets=domain_sets)
    placements = {
        "O-A-S1": (0, room_a),
        "O-B-S1": (0, room_b),
        "O-L-S1": (1, room_a),
        "O-L2-S1": (12, tiny_problem.room_index["LAB"]),
    }
    solution = Solution([placements[event.event_id] for event in problem.events])
    baseline = solution.clone()
    penalty = RepairPenalty(problem, baseline.placements, 20.0, solution.placements)
    return problem, solution, baseline, penalty


def test_level2_moves_one_blocker_and_records_reason(tiny_problem) -> None:
    problem, solution, baseline, penalty = _ejection_scenario(
        tiny_problem, blocker_can_move=True
    )
    outcome = level2_eject(
        problem,
        solution,
        [problem.event_index["O-B-S1"]],
        baseline.placements,
        penalty,
        depth=2,
        candidates=10,
        max_blockers=2,
        time_cap_s=2.0,
    )
    assert outcome.stats["successes"] >= 1
    assert outcome.changed["O-B-S1"] == (2, "ejected_blocker")
    assert "O-L-S1" in outcome.changed
    assert verify(problem, solution).hard_violations == 0


def test_level2_failed_ejection_restores_bit_identical_state(tiny_problem) -> None:
    problem, solution, baseline, penalty = _ejection_scenario(
        tiny_problem, blocker_can_move=False
    )
    before = list(solution.placements)
    penalty_before = penalty.value()
    outcome = level2_eject(
        problem,
        solution,
        [problem.event_index["O-B-S1"]],
        baseline.placements,
        penalty,
        depth=2,
        candidates=10,
        max_blockers=2,
        time_cap_s=2.0,
    )
    assert outcome.changed == {}
    assert solution.placements == before
    assert penalty.value() == pytest.approx(penalty_before)
    assert solution._cache is not None
    fresh = build_cache(problem, solution)
    cache = solution._cache
    assert (cache.teacher_occ == fresh.teacher_occ).all()
    assert (cache.section_occ == fresh.section_occ).all()
    assert (cache.room_occ == fresh.room_occ).all()
    assert cache.signature == fresh.signature


def test_level3_unlocks_neighbour_but_never_locked_events(tiny_problem) -> None:
    room_a = tiny_problem.room_index["R-A"]
    room_b = tiny_problem.room_index["R-B"]
    lab = tiny_problem.room_index["LAB"]
    solution = Solution([(0, room_a), (0, room_b), (6, lab), (12, lab)])
    baseline = solution.clone()
    penalty = RepairPenalty(
        tiny_problem, baseline.placements, 20.0, solution.placements
    )
    outcome = level3_search(
        tiny_problem,
        solution,
        [tiny_problem.event_index["O-B-S1"]],
        baseline.placements,
        penalty,
        params={
            "level3_max_evaluations": 2500,
            "level3_time_cap_s": 2.0,
            "neighbourhood_days": 1,
            "neighbourhood_cap": 80,
            "level3_sa_params": {},
        },
        seed=0,
    )
    assert outcome.stats["time_cap_fired"] is False
    assert verify(tiny_problem, solution).hard_violations == 0
    assert outcome.changed["O-A-S1"][0] == 3
    assert outcome.changed["O-A-S1"][1] == "neighbourhood_reopt"
    assert solution.placements[2] == (6, lab)
    assert solution.placements[3] == (12, lab)


def test_repair_level3_warning_when_a_neighbour_moves(
    tiny_dataset, tiny_problem, monkeypatch
) -> None:
    import importlib

    repair_module = importlib.import_module("timetabler.repair.repair")

    baseline = _valid_solution(tiny_problem)
    room_a = tiny_problem.room_index["R-A"]
    room_b = tiny_problem.room_index["R-B"]
    lab = tiny_problem.room_index["LAB"]
    clashing = Solution([(1, room_a), (1, room_b), (6, lab), (12, lab)])

    def no_op(*args, **kwargs):
        del args, kwargs
        return LevelOutcome()

    real_build_problem = repair_module.build_problem

    def restricted_build(dataset, hard_rules=()):
        problem = real_build_problem(dataset, hard_rules=hard_rules)
        domains = dict(problem.domains)
        domains["O-A-S1"] = ((1, room_a),)
        domain_sets = tuple(
            frozenset(domains[event.event_id]) for event in problem.events
        )
        return replace(problem, domains=domains, domain_sets=domain_sets)

    monkeypatch.setattr(repair_module, "level1_reinsert", no_op)
    monkeypatch.setattr(repair_module, "level2_eject", no_op)
    monkeypatch.setattr(repair_module, "build_problem", restricted_build)
    monkeypatch.setattr(
        repair_module, "_provisional_solution", lambda *args, **kwargs: clashing.clone()
    )
    result = repair(
        tiny_problem,
        baseline,
        room_closed(tiny_dataset, "R-A", days=["Mon"], periods=[0]),
        params={
            "max_level": 3,
            "level3_max_evaluations": 2500,
            "level3_time_cap_s": 2.0,
        },
        seed=0,
    )
    assert result.status == "repaired"
    assert result.level_reached == 3
    assert result.warnings
    assert result.warnings[0].startswith("Level 3 used:")
    assert any(
        change.reason == "neighbourhood_reopt" for change in result.changes
    )
    assert result.solution.placements[2] == (6, lab)
    assert result.solution.placements[3] == (12, lab)


def test_repair_no_op_when_disruption_hits_nothing(tiny_dataset, tiny_problem) -> None:
    baseline = _valid_solution(tiny_problem)
    disruption = room_closed(tiny_dataset, "R-B", days=["Mon"], periods=[0])
    result = repair(tiny_problem, baseline, disruption, params={"max_level": 1})
    assert result.status == "no_op"
    assert result.level_reached == 0
    assert result.changes == []
    assert result.affected_events == ()
    assert result.feasible


def _one_room_partial_case():
    config = TimetableConfig()
    total = config.total_slots
    availability = {
        (teacher_id, slot): "available" if slot in (0, 1) else "blocked"
        for teacher_id in ("T1", "T2")
        for slot in range(total)
    }
    dataset = Dataset(
        config=config,
        courses={
            "C1": Course(
                course_id="C1",
                title="C1",
                credit_hours=1,
                type="lecture",
                weekly_contact_slots=1,
                session_pattern="1",
            ),
            "C2": Course(
                course_id="C2",
                title="C2",
                credit_hours=1,
                type="lecture",
                weekly_contact_slots=1,
                session_pattern="1",
            ),
        },
        sections={
            "S1": Section(section_id="S1", program="CS", semester=5, size=10),
            "S2": Section(section_id="S2", program="CS", semester=5, size=10),
        },
        teachers={
            "T1": Teacher(teacher_id="T1", name="T1"),
            "T2": Teacher(teacher_id="T2", name="T2"),
        },
        rooms={"R1": Room(room_id="R1", type="lecture", capacity=50, building="Main")},
        offerings=[
            Offering(offering_id="O1", course_id="C1", section_ids=["S1"], teacher_id="T1"),
            Offering(offering_id="O2", course_id="C2", section_ids=["S2"], teacher_id="T2"),
        ],
        availability=availability,
    )
    problem = build_problem(dataset)
    solution = Solution([(0, problem.room_index["R1"]), (1, problem.room_index["R1"])])
    disruption = room_closed(dataset, "R1", days=["Mon"], periods=[1])
    return dataset, problem, solution, disruption


def test_repair_partial_fails_safe_with_unplaceable_reasons() -> None:
    _, problem, solution, disruption = _one_room_partial_case()
    baseline_before = list(solution.placements)
    result = repair(problem, solution, disruption, params={"max_level": 3}, seed=0)
    assert result.status == "partial"
    assert result.feasible is False
    assert result.cost_after is not None and result.cost_after.hard_violations > 0
    assert result.unplaceable
    assert {item.event_id for item in result.unplaceable} >= {"O1-S1", "O2-S1"}
    assert all(item.reason for item in result.unplaceable)
    assert result.suggested_action == "full_resolve"
    assert result.solution is not None
    assert solution.placements == baseline_before


def test_repair_impossible_on_new_teacher_overload(tiny_dataset, tiny_problem) -> None:
    baseline = _valid_solution(tiny_problem)
    baseline_before = list(baseline.placements)
    disruption = teacher_unavailable(tiny_dataset, "T-A", whole_week=True)
    result = repair(tiny_problem, baseline, disruption, params={"max_level": 1})
    assert result.status == "impossible"
    assert result.new_problem is None
    assert result.solution is None
    assert result.issues
    assert not result.feasible
    assert result.level_reached == 0
    assert baseline.placements == baseline_before


def test_repair_params_validate_unknown_and_ranges() -> None:
    assert resolve_repair_params(None)["max_level"] == 3
    with pytest.raises(ValueError):
        resolve_repair_params({"nope": 1})
    with pytest.raises(ValueError):
        resolve_repair_params({"max_level": 4})
    with pytest.raises(ValueError):
        resolve_repair_params({"lambda_perturbation": -1})


def test_event_delta_scale_and_shared_section_extra(tiny_problem) -> None:
    index = tiny_problem.event_index["O-A-S1"]
    baseline = (0, tiny_problem.room_index["R-A"])
    assert event_delta(tiny_problem, index, baseline, baseline) == 0
    assert event_delta(tiny_problem, index, baseline, (0, tiny_problem.room_index["R-B"])) == 1
    assert event_delta(tiny_problem, index, baseline, (2, tiny_problem.room_index["R-A"])) == 2
    assert event_delta(tiny_problem, index, baseline, (6, tiny_problem.room_index["R-A"])) == 3

    # A three-slot lab is still one event, so its delta is not multiplied.
    lab_index = tiny_problem.event_index["O-L-S1"]
    assert event_delta(
        tiny_problem,
        lab_index,
        (6, tiny_problem.room_index["LAB"]),
        (12, tiny_problem.room_index["LAB"]),
    ) == 3


def test_event_delta_shared_elective_extra_section(tiny_dataset) -> None:
    offerings = [
        offering.model_copy(update={"section_ids": ["SEC-A", "SEC-B"]})
        if offering.offering_id == "O-A"
        else offering
        for offering in tiny_dataset.offerings
    ]
    problem = build_problem(tiny_dataset.model_copy(update={"offerings": offerings}))
    index = problem.event_index["O-A-S1"]
    baseline = (0, problem.room_index["R-B"])
    assert event_delta(problem, index, baseline, (2, problem.room_index["R-B"])) == 3


def test_repair_penalty_incremental_matches_recompute_for_all_moves(tiny_problem) -> None:
    baseline = _valid_solution(tiny_problem)
    solution = baseline.clone()
    penalty = RepairPenalty(tiny_problem, baseline.placements, 20.0, solution.placements)
    rng = np.random.default_rng(5)
    seen = set()
    for _ in range(250):
        for kind in MOVABLE_KINDS:
            move = sample_legal_move(tiny_problem, solution, rng, kind, attempts=60)
            if move is None:
                continue
            expected_change = penalty.delta(tiny_problem, solution, move)
            before = penalty.value()
            apply_move_inplace(tiny_problem, solution, move)
            penalty.apply(tiny_problem, solution, move)
            assert penalty.value() == pytest.approx(before + expected_change, abs=1e-12)
            assert penalty.perturbation() == penalty.recompute()
            seen.add(kind)
    assert seen == set(MOVABLE_KINDS)


def _neighbourhood_problem(tiny_dataset):
    courses = dict(tiny_dataset.courses)
    courses["C-C"] = Course(
        course_id="C-C",
        title="C",
        credit_hours=1,
        type="lecture",
        weekly_contact_slots=1,
        session_pattern="1",
    )
    sections = dict(tiny_dataset.sections)
    sections["SEC-C"] = Section(section_id="SEC-C", program="CS", semester=5, size=25)
    teachers = dict(tiny_dataset.teachers)
    teachers["T-C"] = Teacher(teacher_id="T-C", name="Teacher C")
    offerings = [
        *tiny_dataset.offerings,
        Offering(offering_id="O-C", course_id="C-C", section_ids=["SEC-C"], teacher_id="T-C"),
    ]
    dataset = tiny_dataset.model_copy(
        update={
            "courses": courses,
            "sections": sections,
            "teachers": teachers,
            "offerings": offerings,
        }
    )
    return build_problem(dataset)


def test_level1_prefers_room_only_when_soft_cost_is_equal(tiny_dataset) -> None:
    rooms = dict(tiny_dataset.rooms)
    rooms["R-B"] = rooms["R-B"].model_copy(update={"capacity": 30})
    dataset = tiny_dataset.model_copy(update={"rooms": rooms})
    problem = build_problem(dataset)
    baseline = Solution(
        [
            (0, problem.room_index["R-A"]),
            (1, problem.room_index["R-B"]),
            (6, problem.room_index["LAB"]),
            (12, problem.room_index["LAB"]),
        ]
    )
    result = repair(
        problem,
        baseline,
        room_closed(dataset, "R-A", days=["Mon"], periods=[0]),
        params={"max_level": 1},
    )
    assert result.status == "repaired"
    assert len(result.changes) == 1
    change = result.changes[0]
    assert change.kind == "room"
    assert change.delta == 1
    assert change.new[0] == change.old[0]


def test_random_base_repairs_are_byte_exact_and_never_worse_than_levels(
    base_problem, near_feasible_solution
) -> None:
    baseline = near_feasible_solution.clone()
    rng = np.random.default_rng(8080)
    kinds = ("teacher_unavailable", "room_closed", "teacher_unavailable")
    for index, kind in enumerate(kinds):
        disruption = random_disruption(
            base_problem, baseline, rng, kind=kind, scope="day"
        )
        result = repair(
            base_problem,
            baseline,
            disruption,
            params={"max_level": 3, "level3_max_evaluations": 800},
            seed=index,
        )
        assert result.status in {"repaired", "partial"}
        assert result.solution is not None
        changed_ids = {change.event_id for change in result.changes}
        for event_index, event in enumerate(base_problem.events):
            if event.event_id not in changed_ids:
                assert (
                    result.solution.placements[event_index]
                    == baseline.placements[event_index]
                )
        oracle = diff_solutions(
            base_problem, baseline, result.new_problem, result.solution
        )
        assert [
            (change.event_id, change.old, change.new, change.kind, change.delta)
            for change in result.changes
        ] == [
            (change.event_id, change.old, change.new, change.kind, change.delta)
            for change in oracle
        ]
        allowed = set(result.affected_events)
        allowed.update(
            change.event_id
            for change in result.changes
            if change.reason == "ejected_blocker"
        )
        if result.level_reached == 3:
            affected = [
                base_problem.event_index[event_id]
                for event_id in result.affected_events
            ]
            unlocked = unlock_neighbourhood(
                base_problem,
                baseline,
                affected,
                days=int(result.params["neighbourhood_days"]),
                cap=int(result.params["neighbourhood_cap"]),
            )
            allowed.update(
                base_problem.events[event_index].event_id
                for event_index in unlocked
            )
        assert changed_ids <= allowed
        if result.cost_after is not None:
            final_key = (
                result.cost_after.hard_violations,
                result.repair_cost,
            )
            for level_stats in result.stats.get("levels", {}).values():
                assert final_key <= (
                    int(level_stats["hv_after"]),
                    float(level_stats["repair_cost_after"]),
                )


def test_impossible_on_room_closure_with_empty_domains() -> None:
    dataset, problem, solution, _ = _one_room_partial_case()
    baseline_before = list(solution.placements)
    result = repair(
        problem,
        solution,
        room_closed(dataset, "R1", whole_week=True),
        params={"max_level": 3},
    )
    assert result.status == "impossible"
    assert result.new_problem is None
    assert result.solution is None
    assert result.full_evaluations == 0
    assert result.unplaceable
    assert any(item.explanation is not None for item in result.unplaceable)
    assert solution.placements == baseline_before


def test_repair_is_deterministic_including_level3() -> None:
    dataset, problem, solution, disruption = _one_room_partial_case()
    params = {
        "max_level": 3,
        "level3_max_evaluations": 500,
        "level3_time_cap_s": 2.0,
    }
    first = repair(problem, solution, disruption, params=params, seed=7)
    second = repair(problem, solution, disruption, params=params, seed=7)
    assert first.status == second.status == "partial"
    assert first.deterministic is True and second.deterministic is True
    assert first.solution.placements == second.solution.placements
    assert first.changes == second.changes
    assert first.level_reached == second.level_reached
    assert first.perturbation == second.perturbation
    assert first.cost_after.total == second.cost_after.total
    assert first.delta_soft == second.delta_soft


def test_random_disruption_is_deterministic_non_empty_and_covers_scopes(
    tiny_problem,
) -> None:
    solution = _valid_solution(tiny_problem)
    first = random_disruption(
        tiny_problem, solution, np.random.default_rng(2026)
    )
    second = random_disruption(
        tiny_problem, solution, np.random.default_rng(2026)
    )
    assert first == second
    assert preview_disruption(tiny_problem, solution, first).count > 0

    kinds = set()
    scopes = set()
    rng = np.random.default_rng(12345)
    for _ in range(200):
        disruption = random_disruption(tiny_problem, solution, rng)
        assert preview_disruption(tiny_problem, solution, disruption).count > 0
        kinds.add(disruption.kind)
        scopes.add(len(disruption.slots))
    assert kinds == {"teacher_unavailable", "room_closed"}
    assert scopes == {2, 3, tiny_problem.config.slots_per_day, tiny_problem.config.total_slots}


def test_full_resolve_warm_and_cold_reach_feasible_and_report_like_repair(
    tiny_dataset, tiny_problem
) -> None:
    baseline = _valid_solution(tiny_problem)
    disruption = teacher_unavailable(tiny_dataset, "T-A", days=["Mon"], periods=[0])
    results = [
        full_resolve(
            tiny_problem,
            baseline,
            disruption,
            algorithm="sa",
            params={"max_evaluations": 1500, "time_budget_s": 2.0},
            seed=0,
            warm_start=warm,
        )
        for warm in (True, False)
    ]
    for result in results:
        assert result.status == "repaired"
        assert result.feasible
        assert result.verification is not None and result.verification.hard_violations == 0
        assert result.level_reached == 0
        assert result.stats["strategy"] in {
            "full_resolve_warm",
            "full_resolve_cold",
        }
        assert result.cost_after is not None
        assert result.repair_cost == pytest.approx(
            result.cost_after.total
            + DEFAULT_PARAMS["lambda_perturbation"] * result.perturbation,
            abs=1e-9,
        )
        assert result.changes
    assert results[0].stats["warm_start_initial_cost"] == pytest.approx(
        results[0].stats["provisional_cost"]
    )
    assert results[1].stats["warm_start_initial_cost"] is None


def test_diff_solutions_and_csv_columns(tiny_problem) -> None:
    baseline = _valid_solution(tiny_problem)
    changed = baseline.clone()
    changed.placements[0] = (0, tiny_problem.room_index["R-B"])
    changed.placements[1] = (7, tiny_problem.room_index["R-B"])  # day change

    changes = diff_solutions(tiny_problem, baseline, tiny_problem, changed)
    assert [change.event_id for change in changes] == ["O-A-S1", "O-B-S1"]
    assert changes[0].kind == "room"
    assert changes[0].delta == 1
    assert changes[1].kind == "day"
    assert changes[1].delta == 3

    rows = diff_rows(changes)
    assert list(rows[0]) == list(DIFF_COLUMNS)
    parsed = list(csv.DictReader(io.StringIO(diff_to_csv(changes))))
    assert list(parsed[0]) == list(DIFF_COLUMNS)
    assert parsed[0]["event_id"] == "O-A-S1"
    assert parsed[0]["sections"] == "SEC-A"
    assert parsed[1]["change_kind"] == "day"
    assert int(parsed[0]["delta"]) == 1


def test_version_store_clone_apply_undo_redo_and_no_number_reuse(tiny_problem) -> None:
    baseline = _valid_solution(tiny_problem)
    store = VersionStore(tiny_problem, baseline)
    assert store.current.version == 0
    assert store.undo() is None
    assert store.redo() is None

    new_solution = baseline.clone()
    new_solution.placements[0] = (0, tiny_problem.room_index["R-B"])
    disruption = room_closed(tiny_problem.dataset, "R-A", days=["Mon"], periods=[0])

    def result_for(solution):
        return SimpleNamespace(
            status="repaired",
            disruption=disruption,
            new_problem=tiny_problem,
            solution=solution,
            to_dict=lambda: {"status": "repaired"},
        )

    version = store.apply(result_for(new_solution))
    assert version.version == 1
    assert version.parent == 0
    stored_before = list(store.current.solution.placements)
    new_solution.placements[0] = (99, 99)  # caller mutation must not leak
    assert store.current.solution.placements == stored_before

    assert store.undo().version == 0
    assert len(store.history()) == 2
    assert store.redo().version == 1

    assert store.undo().version == 0
    second = store.apply(result_for(baseline.clone()))
    assert second.version == 2
    assert second.parent == 0
    assert [item.version for item in store.history()] == [0, 2]


def test_neighbourhoods_share_teacher_section_and_room_type(tiny_dataset) -> None:
    problem = _neighbourhood_problem(tiny_dataset)
    placements = {
        "O-A-S1": (0, problem.room_index["R-A"]),
        "O-B-S1": (1, problem.room_index["R-B"]),
        "O-L-S1": (6, problem.room_index["LAB"]),
        "O-L2-S1": (12, problem.room_index["LAB"]),
    }
    o_c = next(placement for placement in problem.domains["O-C-S1"] if placement[0] // 6 == 1)
    solution = Solution(
        [placements.get(event.event_id, o_c) for event in problem.events]
    )
    affected = [problem.event_index["O-A-S1"]]
    related = related_neighbourhood(problem, solution, affected, days=1)
    assert [problem.events[index].event_id for index in related] == ["O-B-S1"]

    unlocked = unlock_neighbourhood(problem, solution, affected, days=1, cap=80)
    unlocked_ids = [problem.events[index].event_id for index in unlocked]
    assert "O-B-S1" in unlocked_ids
    assert "O-C-S1" in unlocked_ids  # room type only
    assert not set(unlocked) & set(affected)
    assert len(unlock_neighbourhood(problem, solution, affected, days=1, cap=1)) == 1


@pytest.mark.slow
def test_twenty_random_base_scenarios_report_and_verify(
    base_problem, near_feasible_solution
) -> None:
    baseline = near_feasible_solution.clone()
    rng = np.random.default_rng(20261208)
    rows = []
    for index in range(20):
        kind = "teacher_unavailable" if index % 2 == 0 else "room_closed"
        scope = "slots" if index % 5 == 4 else "day"
        disruption = random_disruption(
            base_problem, baseline, rng, kind=kind, scope=scope
        )
        result = repair(base_problem, baseline, disruption, seed=index)
        rows.append(
            {
                "kind": kind,
                "status": result.status,
                "moved": result.moved_count,
                "fraction": result.moved_fraction,
                "delta_soft": result.delta_soft,
                "runtime": result.runtime_s,
                "level": result.level_reached,
            }
        )
        if result.status == "repaired":
            assert result.verification is not None
            assert result.verification.hard_violations == 0
            assert result.feasible
        if result.status == "partial":
            assert result.unplaceable
            assert result.suggested_action == "full_resolve"
        assert result.solution is not None
        changed_ids = {change.event_id for change in result.changes}
        for event_index, event in enumerate(base_problem.events):
            if event.event_id not in changed_ids:
                assert (
                    result.solution.placements[event_index]
                    == baseline.placements[event_index]
                )
        oracle = diff_solutions(
            base_problem, baseline, result.new_problem, result.solution
        )
        assert [
            (change.event_id, change.old, change.new, change.delta)
            for change in result.changes
        ] == [
            (change.event_id, change.old, change.new, change.delta)
            for change in oracle
        ]

    repaired = sum(row["status"] == "repaired" for row in rows)
    levels = {level: sum(row["level"] == level for row in rows) for level in (0, 1, 2, 3)}
    summary = {
        "success": f"{repaired}/{len(rows)}",
        "median_moved": statistics.median(row["moved"] for row in rows),
        "median_fraction": statistics.median(row["fraction"] for row in rows),
        "median_delta_soft": statistics.median(
            row["delta_soft"] for row in rows if row["delta_soft"] is not None
        ),
        "median_runtime_s": statistics.median(row["runtime"] for row in rows),
        "levels": levels,
    }
    print("repair 20-scenario summary:", summary)
    assert statistics.median(row["runtime"] for row in rows) < 10.0
