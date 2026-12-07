"""Solution placements, move semantics and occupancy cache primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Literal, Sequence, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .problem import Problem

Placement = tuple[int, int]
MoveKind = Literal["relocate", "swap", "room", "day", "lab_swap"]


@dataclass
class EvalCache:
    """Count tables used by hard-constraint and local-search helpers."""

    teacher_occ: np.ndarray
    section_occ: np.ndarray
    room_occ: np.ndarray
    signature: tuple[Placement, ...] | None = None
    problem_key: tuple[object, ...] | None = None
    breakdown: object | None = None

    def clone(self) -> EvalCache:
        return EvalCache(
            self.teacher_occ.copy(),
            self.section_occ.copy(),
            self.room_occ.copy(),
            self.signature,
            self.problem_key,
            deepcopy(self.breakdown),
        )


@dataclass
class Solution:
    """Placements aligned positionally with ``problem.events``."""

    placements: list[Placement]
    _cache: EvalCache | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_placements(cls, placements: "Sequence[Placement]") -> Solution:
        """Build a solution from an arbitrary placement sequence.

        Solver code often produces placements as a list, tuple or numpy row;
        this keeps that conversion in one place and makes the cache contract
        (``None`` until evaluated) explicit.
        """

        return cls(list(placements))

    def clone(self) -> Solution:
        return Solution(list(self.placements), self._cache.clone() if self._cache is not None else None)

    def get(self, problem: Problem, event_id: str) -> Placement:
        return self.placements[problem.event_index[event_id]]

    def set(self, problem: Problem, event_id: str, placement: Placement) -> None:
        self.placements[problem.event_index[event_id]] = placement
        self._cache = None


def cache_matches(problem: Problem, solution: Solution, cache: EvalCache | None) -> bool:
    """Return whether ``cache`` was built for this exact solution and problem.

    The problem key intentionally uses ``id(problem)`` plus the weights: two
    structurally identical problems are still distinct inputs, and a reweighted
    problem must invalidate costs computed under the old weights.
    """

    return (
        cache is not None
        and cache.signature == tuple(solution.placements)
        and cache.problem_key == (id(problem), problem.config.hard_weight, tuple(sorted(problem.config.weights.items())))
    )


@dataclass(frozen=True)
class Move:
    """A single neighborhood operation supported by Spec 2."""

    kind: MoveKind
    event_id: str
    new_start: int | None = None
    new_room_idx: int | None = None
    other_event_id: str | None = None


@dataclass(frozen=True)
class UndoToken:
    """Snapshot required to restore an in-place move exactly."""

    placements: tuple[Placement, ...]
    cache: EvalCache | None


class IllegalMoveError(ValueError):
    """Raised when a move is malformed or leaves an event's legal domain."""


def adjust_event_occupancy(problem: Problem, tables, event_idx: int, placement: Placement, amount: int) -> None:
    """Add or remove one event's cells from teacher/section/room count tables.

    Shared by the incremental delta evaluator and ``apply_move_inplace`` so the
    two can never disagree about which cells an event occupies.
    """

    teacher_occ, section_occ, room_occ = tables
    event = problem.events[event_idx]
    start, room_idx = placement
    if not 0 <= room_idx < len(problem.room_ids):
        return
    for slot in range(max(0, start), min(problem.config.total_slots, start + event.duration)):
        teacher_occ[problem.event_teacher[event_idx], slot] += amount
        room_occ[room_idx, slot] += amount
        for section in problem.event_sections[event_idx]:
            section_occ[section, slot] += amount


def build_cache(problem: Problem, solution: Solution) -> EvalCache:
    """Rebuild occupancy counts from placements, independent of move history."""

    total = problem.config.total_slots
    teacher = np.zeros((len(problem.teacher_ids), total), dtype=np.int16)
    section = np.zeros((len(problem.section_ids), total), dtype=np.int16)
    room = np.zeros((len(problem.room_ids), total), dtype=np.int16)
    for index, event in enumerate(problem.events[: len(solution.placements)]):
        start, room_idx = solution.placements[index]
        if not 0 <= room_idx < len(problem.room_ids):
            continue
        t = problem.teacher_index[event.teacher_id]
        for slot in range(start, min(start + event.duration, total)):
            if slot < 0:
                continue
            teacher[t, slot] += 1
            room[room_idx, slot] += 1
            for sid in event.section_ids:
                section[problem.section_index[sid], slot] += 1
    return EvalCache(
        teacher,
        section,
        room,
        signature=tuple(solution.placements),
        problem_key=(id(problem), problem.config.hard_weight, tuple(sorted(problem.config.weights.items()))),
    )


def _resulting_placements(problem: Problem, solution: Solution, move: Move) -> list[Placement]:
    if move.event_id not in problem.event_index:
        raise IllegalMoveError(f"unknown event {move.event_id!r}")
    placements = list(solution.placements)
    idx = problem.event_index[move.event_id]
    start, room = placements[idx]
    if move.kind == "relocate":
        if move.new_start is None or move.new_room_idx is None:
            raise IllegalMoveError("relocate requires new_start and new_room_idx")
        placements[idx] = (move.new_start, move.new_room_idx)
    elif move.kind == "room":
        if move.new_room_idx is None:
            raise IllegalMoveError("room move requires new_room_idx")
        placements[idx] = (start, move.new_room_idx)
    elif move.kind == "day":
        if move.new_start is None:
            raise IllegalMoveError("day move requires new_start")
        if move.new_start % problem.config.slots_per_day != start % problem.config.slots_per_day:
            raise IllegalMoveError("day move must preserve the period")
        if move.new_start // problem.config.slots_per_day == start // problem.config.slots_per_day:
            raise IllegalMoveError("day move must change the day")
        placements[idx] = (move.new_start, room if move.new_room_idx is None else move.new_room_idx)
    elif move.kind in {"swap", "lab_swap"}:
        if move.other_event_id is None or move.other_event_id not in problem.event_index:
            raise IllegalMoveError(f"{move.kind} requires a known other_event_id")
        other_idx = problem.event_index[move.other_event_id]
        if other_idx == idx:
            raise IllegalMoveError("cannot swap an event with itself")
        other_start, other_room = placements[other_idx]
        event, other = problem.events[idx], problem.events[other_idx]
        if event.duration != other.duration:
            raise IllegalMoveError("swap requires events with equal duration")
        if move.kind == "lab_swap" and (event.duration != 3 or other.duration != 3):
            raise IllegalMoveError("lab_swap requires two 3-slot lab events")
        placements[idx] = (other_start, room)
        placements[other_idx] = (start, other_room)
    else:
        raise IllegalMoveError(f"unknown move kind {move.kind!r}")
    return placements


def is_legal_move(problem: Problem, solution: Solution, move: Move) -> bool:
    """Check move structure and ensure every resulting placement is in-domain."""

    try:
        placements = _resulting_placements(problem, solution, move)
    except (IllegalMoveError, IndexError, KeyError, TypeError):
        return False
    if len(placements) != len(problem.events):
        return False
    changed = [problem.event_index[move.event_id]]
    if move.other_event_id is not None and move.other_event_id in problem.event_index:
        changed.append(problem.event_index[move.other_event_id])
    return all(placements[i] in problem.domain_sets[i] for i in changed)


def apply_move(problem: Problem, solution: Solution, move: Move) -> Solution:
    """Apply a legal move to a cloned solution, preserving the caller's state."""

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    clone = solution.clone()
    clone.placements = _resulting_placements(problem, solution, move)
    clone._cache = build_cache(problem, clone)
    return clone


def apply_move_inplace(problem: Problem, solution: Solution, move: Move) -> UndoToken:
    """Apply a legal move in place and return an exact undo token.

    Every cache field is updated incrementally: the three occupancy tables by
    removing the old cells and adding the new ones, the signature from the new
    placements, and the cached breakdown (including its per-teacher and
    per-section tables) from the incremental delta evaluator.  A full rebuild
    for every mutation would dominate a GA generation, while this path keeps
    the cache bit-for-bit equal to ``build_cache`` + ``evaluate`` (tested).
    """

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    if not cache_matches(problem, solution, solution._cache):
        solution._cache = build_cache(problem, solution)
    token = UndoToken(tuple(solution.placements), solution._cache.clone())
    # Keep a valid cost snapshot alongside the occupancy cache so the next
    # mutation/repair step can obtain its baseline in O(1).
    from timetabler.constraints.delta import delta

    updated_breakdown = delta(problem, solution, move)
    placements_after = _resulting_placements(problem, solution, move)
    cache = solution._cache
    assert cache is not None
    changed = [problem.event_index[move.event_id]]
    if move.other_event_id is not None and move.other_event_id in problem.event_index:
        other = problem.event_index[move.other_event_id]
        if other != changed[0]:
            changed.append(other)
    tables = (cache.teacher_occ, cache.section_occ, cache.room_occ)
    for index in changed:
        adjust_event_occupancy(problem, tables, index, solution.placements[index], -1)
        adjust_event_occupancy(problem, tables, index, placements_after[index], 1)
    solution.placements = placements_after
    cache.signature = tuple(placements_after)
    cache.breakdown = updated_breakdown
    return token


def _apply_move_inplace_reference(problem: Problem, solution: Solution, move: Move) -> UndoToken:
    """Previous full-rebuild implementation, retained as a test oracle."""

    if not is_legal_move(problem, solution, move):
        raise IllegalMoveError(f"illegal move: {move}")
    token = UndoToken(tuple(solution.placements), solution._cache.clone() if solution._cache else None)
    from timetabler.constraints.delta import delta

    updated_breakdown = delta(problem, solution, move)
    solution.placements = _resulting_placements(problem, solution, move)
    solution._cache = build_cache(problem, solution)
    solution._cache.breakdown = updated_breakdown
    return token


def undo_move(problem: Problem, solution: Solution, token: UndoToken) -> None:
    """Restore the exact placements and occupancy snapshot from a move token."""

    del problem
    solution.placements = list(token.placements)
    solution._cache = token.cache.clone() if token.cache is not None else None


def random_solution(problem: Problem, seed: int) -> Solution:
    """Choose an independent uniformly random legal placement for each event."""

    rng = np.random.default_rng(seed)
    placements = [problem.domains[event.event_id][int(rng.integers(len(problem.domains[event.event_id])))] for event in problem.events]
    return Solution(placements)
