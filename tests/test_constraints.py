"""Acceptance-level tests for Spec 2 model and shared evaluation primitives."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from timetabler.data import load_dataset
from timetabler.model import EmptyDomainError, Move, Solution, Violation, apply_move, build_problem, explain_domain, random_solution, verify
from timetabler.constraints import PROFILES, delta, delta_total, evaluate, move_effects, reweight
from timetabler.constraints import conflict_events
from timetabler.constraints.moves import _conflict_events_reference


def _valid_solution(problem) -> Solution:
    starts = {
        "O-A-S1": (0, problem.room_index["R-A"]),
        "O-B-S1": (1, problem.room_index["R-B"]),
        "O-L-S1": (6, problem.room_index["LAB"]),
        "O-L2-S1": (12, problem.room_index["LAB"]),
    }
    return Solution([starts[event.event_id] for event in problem.events])


def test_expansion_and_domains_are_deterministic(tiny_dataset, tiny_problem) -> None:
    first = build_problem(tiny_dataset)
    second = build_problem(tiny_dataset)
    assert [event.event_id for event in first.events] == ["O-A-S1", "O-B-S1", "O-L-S1", "O-L2-S1"]
    assert first.events == second.events
    assert first.domains == second.domains
    assert min(map(len, first.domains.values())) > 0
    assert all(start % first.config.slots_per_day <= 3 for start, _ in first.domains["O-L-S1"])


def test_base_dataset_expands_to_255_events() -> None:
    dataset, report = load_dataset("data/base")
    assert dataset is not None, report
    problem = build_problem(dataset)
    assert len(problem.events) == 255
    assert all(problem.domains[event.event_id] for event in problem.events)


def test_hard_clashes_match_independent_verifier(tiny_problem) -> None:
    valid = _valid_solution(tiny_problem)
    assert evaluate(tiny_problem, valid).hard_violations == 0
    assert verify(tiny_problem, valid).is_feasible

    invalid = valid.clone()
    invalid.placements[1] = (0, tiny_problem.room_index["R-A"])
    cost = evaluate(tiny_problem, invalid)
    report = verify(tiny_problem, invalid)
    assert cost.hard_by_type == {"H1": 1, "H2": 1, "H4": 1, "H10": 0}
    assert report.hard_violations == cost.hard_violations
    assert {(v.constraint_id, v.slot) for v in report.violations} >= {("H1", 0), ("H2", 0), ("H4", 0)}


def test_verifier_rechecks_by_construction_constraints(tiny_dataset, tiny_problem) -> None:
    valid = _valid_solution(tiny_problem)

    availability = dict(tiny_dataset.availability)
    availability[("T-A", 0)] = "blocked"
    blocked_problem = replace(tiny_problem, dataset=tiny_dataset.model_copy(update={"availability": availability}))
    assert any(v.constraint_id == "H3" for v in verify(blocked_problem, valid).violations)

    sections = dict(tiny_dataset.sections)
    sections["SEC-A"] = sections["SEC-A"].model_copy(update={"size": 60})
    capacity_problem = replace(tiny_problem, dataset=tiny_dataset.model_copy(update={"sections": sections}))
    assert any(v.constraint_id == "H5" for v in verify(capacity_problem, valid).violations)

    wrong_room = valid.clone()
    wrong_room.placements[0] = (0, tiny_problem.room_index["LAB"])
    assert any(v.constraint_id == "H6" for v in verify(tiny_problem, wrong_room).violations)

    crossing_lab = valid.clone()
    crossing_lab.placements[2] = (4, tiny_problem.room_index["LAB"])
    assert any(v.constraint_id == "H9" for v in verify(tiny_problem, crossing_lab).violations)


def test_move_delta_matches_full_evaluation_and_is_pure(tiny_problem) -> None:
    solution = _valid_solution(tiny_problem)
    move = Move("relocate", "O-A-S1", new_start=2, new_room_idx=tiny_problem.room_index["R-A"])
    before = list(solution.placements)
    expected = evaluate(tiny_problem, apply_move(tiny_problem, solution, move))
    actual = delta(tiny_problem, solution, move)
    quick = delta_total(tiny_problem, solution, move)
    assert solution.placements == before
    assert actual.total == expected.total
    assert actual.hard_violations == expected.hard_violations
    assert quick.legal and quick.new_total == expected.total


@pytest.mark.parametrize(
    "move",
    [
        Move("swap", "O-A-S1", other_event_id="O-B-S1"),
        Move("room", "O-A-S1", new_room_idx=2),
        Move("day", "O-A-S1", new_start=6),
        Move("lab_swap", "O-L-S1", other_event_id="O-L2-S1"),
    ],
)
def test_each_move_kind_matches_full_recompute(tiny_problem, move) -> None:
    solution = _valid_solution(tiny_problem)
    actual = delta(tiny_problem, solution, move)
    expected = evaluate(tiny_problem, apply_move(tiny_problem, solution, move))
    assert actual.hard_violations == expected.hard_violations
    assert actual.hard_by_type == expected.hard_by_type
    assert actual.soft_raw == expected.soft_raw
    assert actual.total == pytest.approx(expected.total, abs=1e-9)
    assert actual.soft_normalized == pytest.approx(expected.soft_normalized, abs=1e-9)
    assert actual.soft_weighted == pytest.approx(expected.soft_weighted, abs=1e-9)
    assert actual.per_teacher == pytest.approx(expected.per_teacher, abs=1e-9)
    assert actual.per_section == pytest.approx(expected.per_section, abs=1e-9)
    quick = delta_total(tiny_problem, solution, move)
    assert quick.legal
    assert quick.new_hv == expected.hard_violations
    assert quick.new_total == pytest.approx(expected.total, abs=1e-9)


@pytest.mark.parametrize(
    "move",
    [
        Move("relocate", "O-A-S1", new_start=2, new_room_idx=2),
        Move("swap", "O-A-S1", other_event_id="O-B-S1"),
        Move("room", "O-A-S1", new_room_idx=2),
        Move("day", "O-A-S1", new_start=6),
        Move("lab_swap", "O-L-S1", other_event_id="O-L2-S1"),
    ],
)
def test_move_effects_match_apply_move(tiny_problem, move) -> None:
    """Repair's move-effect helper must be the exact apply_move oracle."""

    solution = _valid_solution(tiny_problem)
    applied = apply_move(tiny_problem, solution, move)
    effects = move_effects(tiny_problem, solution, move)
    assert [index for index, _ in effects] == sorted({tiny_problem.event_index[move.event_id]} | (
        {tiny_problem.event_index[move.other_event_id]} if move.other_event_id else set()
    ))
    for index, placement in effects:
        assert placement == applied.placements[index]


def test_conflict_events_fast_matches_pairwise_reference(base_problem, near_feasible_solution) -> None:
    """The occupancy-based conflict scan must equal the O(n^2) reference."""

    for seed in range(20):
        solution = random_solution(base_problem, seed)
        assert conflict_events(base_problem, solution) == _conflict_events_reference(base_problem, solution)
    assert conflict_events(base_problem, near_feasible_solution) == _conflict_events_reference(
        base_problem, near_feasible_solution
    )


def test_soft_terms_are_nonnegative_and_bounded(tiny_problem) -> None:
    result = evaluate(tiny_problem, random_solution(tiny_problem, 17))
    assert all(value >= 0 for value in result.soft_raw.values())
    assert all(0 <= value <= 1 for value in result.soft_normalized.values())
    assert result.total == pytest.approx(result.hard_penalty + sum(result.soft_weighted.values()))


def test_h10_rule_filters_domains_and_counts_violation(tiny_dataset) -> None:
    class NoFirstSlotRule:
        name = "H10_no_first_slot"

        def placement_ok(self, problem, event, start, room_idx):
            del problem, event, room_idx
            return start % 6 != 0

        def violations(self, problem, placements):
            output = []
            for event, (start, _) in zip(problem.events, placements):
                if start % 6 == 0:
                    output.append(Violation("H10", (event.event_id,), start, self.name))
            return output

    problem = build_problem(tiny_dataset, hard_rules=(NoFirstSlotRule(),))
    assert all(start % 6 != 0 for domain in problem.domains.values() for start, _ in domain)
    solution = _valid_solution(problem)
    cost = evaluate(problem, solution)
    report = verify(problem, solution)
    assert cost.hard_by_type["H10"] == 3
    assert report.hard_violations == cost.hard_violations


def test_domain_filters_explanation_and_reserved_blocks(tiny_dataset) -> None:
    config = tiny_dataset.config.model_copy(update={"reserved_blocks": [0]})
    availability = dict(tiny_dataset.availability)
    availability[("T-A", 0)] = "blocked"
    rooms = dict(tiny_dataset.rooms)
    rooms["R-A"] = rooms["R-A"].model_copy(update={"closed_slots": [1]})
    dataset = tiny_dataset.model_copy(update={"config": config, "availability": availability, "rooms": rooms})
    problem = build_problem(dataset)
    event_id = "O-A-S1"
    assert (0, problem.room_index["R-A"]) not in problem.domains[event_id]
    assert (0, problem.room_index["R-B"]) not in problem.domains[event_id]
    # Reserved blocks remain soft and are not part of domain filtering.
    assert (0, problem.room_index["R-A"]) in build_problem(tiny_dataset).domains[event_id]
    explanation = explain_domain(problem, event_id)
    assert explanation.remaining == len(problem.domains[event_id])
    assert explanation.removed_independently["teacher_availability"] > 0


def test_empty_domains_raise_actionable_error(tiny_dataset) -> None:
    dataset = tiny_dataset.model_copy(update={"rooms": {"LAB": tiny_dataset.rooms["LAB"]}})
    with pytest.raises(EmptyDomainError, match="O-A-S1") as error:
        build_problem(dataset)
    assert error.value.events
    assert len(error.value.explanations) == len(error.value.events)
    assert error.value.explanations[0].event_id in error.value.events


def test_seeded_solution_profiles_and_reweight(tiny_problem) -> None:
    assert random_solution(tiny_problem, 9).placements == random_solution(tiny_problem, 9).placements
    assert set(PROFILES) == {"balanced", "student_centric", "faculty_centric"}
    changed = reweight(tiny_problem, {"S1": 20.0})
    assert changed.events is tiny_problem.events
    assert changed.domains is tiny_problem.domains
    assert changed.config.weights["S1"] == 20.0


def test_verifier_does_not_import_incremental_engine() -> None:
    source = Path("timetabler/model/verify.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(module.startswith("timetabler.constraints") or module.endswith(".domain") for module in imports)
