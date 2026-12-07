"""High-volume incremental delta and in-place cache acceptance tests."""

from __future__ import annotations

from copy import deepcopy
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from timetabler.constraints import current_cost, delta, delta_total, evaluate, sample_legal_move
from timetabler.model import apply_move, apply_move_inplace, build_cache, random_solution, undo_move
from timetabler.model.solution import _apply_move_inplace_reference


MOVE_KINDS = ("relocate", "swap", "room", "day", "lab_swap")


def _assert_breakdowns_match(actual, expected):
    assert actual.hard_violations == expected.hard_violations
    assert actual.hard_by_type == expected.hard_by_type
    assert actual.soft_raw == pytest.approx(expected.soft_raw, abs=1e-9, rel=1e-9)
    assert actual.soft_normalized == pytest.approx(expected.soft_normalized, abs=1e-9, rel=1e-9)
    assert actual.soft_weighted == pytest.approx(expected.soft_weighted, abs=1e-9, rel=1e-9)
    assert actual.total == pytest.approx(expected.total, abs=1e-9, rel=1e-9)
    assert actual.per_teacher == pytest.approx(expected.per_teacher, abs=1e-9, rel=1e-9)
    assert actual.per_section == pytest.approx(expected.per_section, abs=1e-9, rel=1e-9)


def _assert_cache_equals_fresh(problem, solution):
    """Every cache field must equal a from-scratch rebuild and evaluation."""

    cached = solution._cache
    assert cached is not None
    fresh = build_cache(problem, solution)
    assert np.array_equal(cached.teacher_occ, fresh.teacher_occ)
    assert np.array_equal(cached.section_occ, fresh.section_occ)
    assert np.array_equal(cached.room_occ, fresh.room_occ)
    assert cached.signature == fresh.signature == tuple(solution.placements)
    assert cached.problem_key == fresh.problem_key
    cached_breakdown = deepcopy(cached.breakdown)
    expected = evaluate(problem, solution)
    _assert_breakdowns_match(cached_breakdown, expected)


def _assert_cache_equals_reference(actual, expected):
    """Compare two complete caches field by field."""

    assert actual is not None and expected is not None
    assert np.array_equal(actual.teacher_occ, expected.teacher_occ)
    assert np.array_equal(actual.section_occ, expected.section_occ)
    assert np.array_equal(actual.room_occ, expected.room_occ)
    assert actual.signature == expected.signature
    assert actual.problem_key == expected.problem_key
    _assert_breakdowns_match(actual.breakdown, expected.breakdown)


def test_10_delta_matches_full_for_all_move_kinds(base_problem, near_feasible_solution):
    """Check 500 legal moves/kind on both random and near-feasible states."""

    rng = np.random.default_rng(9127)
    states = (
        random_solution(base_problem, 9127),
        near_feasible_solution.clone(),
    )
    for state_idx, solution in enumerate(states):
        baseline_total = evaluate(base_problem, solution).total  # warm baseline/cache once
        for kind in MOVE_KINDS:
            checked = 0
            attempts = 0
            while checked < 500 and attempts < 100_000:
                attempts += 1
                move = sample_legal_move(base_problem, solution, rng, kind, attempts=40)
                if move is None:
                    continue
                original_placements = tuple(solution.placements)
                original_cache = solution._cache.clone() if solution._cache is not None else None
                candidate = apply_move(base_problem, solution, move)
                expected = evaluate(base_problem, candidate)
                actual = delta(base_problem, solution, move)
                quick = delta_total(base_problem, solution, move)
                _assert_breakdowns_match(actual, expected)
                assert quick.legal
                assert quick.new_hv == expected.hard_violations
                assert quick.d_total == pytest.approx(expected.total - baseline_total, abs=1e-9, rel=1e-9)
                assert quick.new_total == pytest.approx(expected.total, abs=1e-9, rel=1e-9)
                assert tuple(solution.placements) == original_placements
                if original_cache is None:
                    assert solution._cache is None
                else:
                    assert np.array_equal(solution._cache.teacher_occ, original_cache.teacher_occ)
                    assert np.array_equal(solution._cache.section_occ, original_cache.section_occ)
                    assert np.array_equal(solution._cache.room_occ, original_cache.room_occ)
                    assert solution._cache.signature == original_cache.signature
                    assert solution._cache.breakdown == original_cache.breakdown
                checked += 1
            assert checked == 500, f"only checked {checked} {kind} moves on state {state_idx}"


def test_11_five_thousand_chained_inplace_moves_and_undos(base_problem, near_feasible_solution):
    """Apply 5,000 seeded moves, undo about 30%, and rebuild-check every 500."""

    rng = np.random.default_rng(55731)
    solution = near_feasible_solution.clone()
    evaluate(base_problem, solution)
    undo_stack = []
    for step in range(1, 5_001):
        if undo_stack and rng.random() < 0.30:
            token = undo_stack.pop()
            undo_move(base_problem, solution, token)
        else:
            kind = MOVE_KINDS[int(rng.integers(len(MOVE_KINDS)))]
            move = sample_legal_move(base_problem, solution, rng, kind, attempts=40)
            if move is None:
                move = sample_legal_move(base_problem, solution, rng, "relocate", attempts=100)
            if move is not None:
                undo_stack.append(apply_move_inplace(base_problem, solution, move))
        if step % 500 == 0:
            _assert_cache_equals_fresh(base_problem, solution)


def test_apply_move_inplace_fast_path_matches_full_rebuild(base_problem, near_feasible_solution):
    """Incremental cache updates must equal the old full-rebuild implementation."""

    rng = np.random.default_rng(4242)
    states = (random_solution(base_problem, 4242), near_feasible_solution.clone())
    for state in states:
        evaluate(base_problem, state)
        for kind in MOVE_KINDS:
            checked = 0
            attempts = 0
            while checked < 100 and attempts < 50_000:
                attempts += 1
                move = sample_legal_move(base_problem, state, rng, kind, attempts=40)
                if move is None:
                    continue
                fast = state.clone()
                slow = state.clone()
                apply_move_inplace(base_problem, fast, move)
                _apply_move_inplace_reference(base_problem, slow, move)
                _assert_cache_equals_reference(fast._cache, slow._cache)
                _assert_cache_equals_fresh(base_problem, fast)
                full = evaluate(base_problem, fast)
                assert current_cost(base_problem, fast) == pytest.approx(
                    (full.total, full.hard_violations), abs=1e-9
                )
                checked += 1
            assert checked == 100, f"only checked {checked} {kind} moves"


def test_15_delta_total_is_at_least_five_times_faster(base_problem):
    """Keep the base-dataset incremental scalar evaluator meaningfully faster."""

    rng = np.random.default_rng(771)
    solution = random_solution(base_problem, 771)
    evaluate(base_problem, solution)
    moves = []
    while len(moves) < 51:
        move = sample_legal_move(base_problem, solution, rng, "relocate", attempts=40)
        if move is not None:
            moves.append(move)
    for move in moves[:5]:
        delta_total(base_problem, solution, move)
    evaluate_times = []
    for _ in range(51):
        started = perf_counter()
        evaluate(base_problem, solution)
        evaluate_times.append((perf_counter() - started) * 1000)
    delta_times = []
    for move in moves:
        started = perf_counter()
        assert delta_total(base_problem, solution, move).legal
        delta_times.append((perf_counter() - started) * 1000)
    speedup = median(evaluate_times) / median(delta_times)
    assert speedup >= 5.0, (
        f"delta_total speedup {speedup:.2f}x < 5x; "
        f"evaluate={median(evaluate_times):.3f}ms, delta_total={median(delta_times):.3f}ms"
    )
