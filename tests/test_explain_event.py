"""Tests for Spec 6 event-level objective explanations."""

from __future__ import annotations

from timetabler.constraints import SEPARABLE_TERMS, evaluate, explain_event
from timetabler.model import random_solution


def test_exact_notes_sum_to_global_weighted_terms(tiny_problem) -> None:
    solution = random_solution(tiny_problem, seed=11)
    cost = evaluate(tiny_problem, solution)
    summed = {term: 0.0 for term in SEPARABLE_TERMS}
    for idx in range(len(tiny_problem.events)):
        for note in explain_event(tiny_problem, solution, idx):
            if note.kind == "exact":
                assert note.amount is not None and note.amount >= 0
                summed[note.term] += note.amount
    for term in SEPARABLE_TERMS:
        assert summed[term] == pytest.approx(cost.soft_weighted[term])


def test_hard_notes_name_clashing_events_and_slots(tiny_problem) -> None:
    solution = random_solution(tiny_problem, seed=3)
    # Force the first two same-section, same-teacher events into the same cell.
    first, second = tiny_problem.events[:2]
    placement = tiny_problem.domains[first.event_id][0]
    solution.placements[tiny_problem.event_index[first.event_id]] = placement
    shared = next(
        candidate
        for candidate in tiny_problem.domains[second.event_id]
        if candidate[0] == placement[0]
    )
    solution.placements[tiny_problem.event_index[second.event_id]] = shared
    notes = explain_event(tiny_problem, solution, tiny_problem.event_index[first.event_id])
    hard = [note for note in notes if note.kind == "hard"]
    assert hard
    assert {note.term for note in hard} >= {"H1", "H2", "H4"}
    assert all(second.event_id in note.related_events for note in hard)
    assert all(" at " in note.message for note in hard)


def test_context_notes_do_not_invent_numeric_attribution(tiny_problem) -> None:
    solution = random_solution(tiny_problem, seed=5)
    notes = explain_event(tiny_problem, solution, 0)
    assert all(note.amount is None for note in notes if note.kind == "context")
    assert all(note.kind in {"hard", "exact", "context"} for note in notes)


import pytest
