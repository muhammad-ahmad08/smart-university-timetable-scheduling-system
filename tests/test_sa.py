"""Spec 4 SA tests: schedules, calibration, move selection, driver and schema."""

from __future__ import annotations

import numpy as np

from timetabler.constraints import sample_legal_move
from timetabler.model import random_solution

MOVABLE_KINDS = ("relocate", "swap", "room", "day", "lab_swap")


def test_sample_legal_move_allowed_never_touches_locked_events(base_problem):
    """The ``allowed`` filter must cover the sampled event and swap partners."""

    solution = random_solution(base_problem, 1234)
    n_events = len(base_problem.events)
    choice = np.random.default_rng(7)
    allowed = frozenset(
        int(index) for index in choice.choice(np.arange(n_events), size=n_events // 2, replace=False)
    )
    mover = np.random.default_rng(99)
    sampled = 0
    for _ in range(500):
        for kind in MOVABLE_KINDS:
            move = sample_legal_move(
                base_problem, solution, mover, kind, attempts=40, allowed=allowed
            )
            if move is None:
                continue
            sampled += 1
            assert base_problem.event_index[move.event_id] in allowed
            if move.other_event_id is not None:
                assert base_problem.event_index[move.other_event_id] in allowed
    assert sampled > 1000, "the filter must not reject nearly every proposal"


def test_sample_legal_move_allowed_none_is_unfiltered_and_stream_stable(base_problem):
    """Omitting ``allowed`` must keep the original draws and event coverage."""

    solution = random_solution(base_problem, 321)
    first_half = frozenset(range(len(base_problem.events) // 2))
    default_rng = np.random.default_rng(5)
    explicit_none_rng = np.random.default_rng(5)
    for _ in range(200):
        default_move = sample_legal_move(
            base_problem, solution, default_rng, "relocate", attempts=40
        )
        explicit_move = sample_legal_move(
            base_problem, solution, explicit_none_rng, "relocate", attempts=40, allowed=None
        )
        assert default_move == explicit_move

    probe = np.random.default_rng(11)
    touched = set()
    for _ in range(500):
        move = sample_legal_move(base_problem, solution, probe, "relocate", attempts=40)
        if move is not None:
            touched.add(base_problem.event_index[move.event_id])
    assert touched - first_half, "allowed=None must not restrict event choice"


def test_sample_legal_move_rejects_explicit_locked_event(base_problem):
    """An explicitly requested but locked event yields no move instead of resampling."""

    solution = random_solution(base_problem, 0)
    allowed = frozenset({0, 1, 2})
    rng = np.random.default_rng(0)
    assert (
        sample_legal_move(
            base_problem, solution, rng, "relocate", event_idx=10, allowed=allowed
        )
        is None
    )
    assert (
        sample_legal_move(base_problem, solution, rng, "swap", event_idx=10, allowed=allowed)
        is None
    )
