"""Spec 5 repair tests: disruption, perturbation, levels, versions and diff."""

from __future__ import annotations

import pytest

from timetabler.data import validate_dataset
from timetabler.model import Solution, build_problem, verify
from timetabler.repair import (
    apply_disruption,
    precheck,
    preview_disruption,
    room_closed,
    teacher_unavailable,
)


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
