"""Seeded random disruptions for tests, E9 and demonstrations."""

from __future__ import annotations

from typing import Literal

import numpy as np

from timetabler.model import Problem, Solution

from .disruption import (
    Disruption,
    preview_disruption,
    room_closed,
    teacher_unavailable,
)

DisruptionKind = Literal["teacher_unavailable", "room_closed"]
DisruptionScope = Literal["day", "week", "slots"]


def random_disruption(
    problem: Problem,
    solution: Solution,
    rng: np.random.Generator,
    kind: DisruptionKind | None = None,
    scope: DisruptionScope | None = None,
) -> Disruption:
    """Draw a deterministic disruption that hits at least one current event.

    A no-op draw would silently shrink E9's denominator, so candidates are
    rejected via the same cheap preview used by the GUI.  Day, slot-block and
    whole-week scopes exercise the three PRD disruption shapes; a slot block is
    two or three consecutive periods on one day.
    """

    if kind is not None and kind not in {"teacher_unavailable", "room_closed"}:
        raise ValueError("kind must be 'teacher_unavailable', 'room_closed' or None")
    if scope is not None and scope not in {"day", "week", "slots"}:
        raise ValueError("scope must be 'day', 'week', 'slots' or None")

    config = problem.config
    total_slots = config.total_slots
    slots_per_day = config.slots_per_day
    days = list(config.days)

    teacher_ids = sorted(
        {
            event.teacher_id
            for index, event in enumerate(problem.events)
            if index < len(solution.placements)
        }
    )
    room_ids = sorted(
        {
            problem.room_ids[solution.placements[index][1]]
            for index in range(len(problem.events))
            if index < len(solution.placements)
        }
    )
    if not teacher_ids and not room_ids:
        raise ValueError("cannot draw a disruption without any placed events")

    for _ in range(4000):
        chosen_kind: DisruptionKind = kind or (
            "teacher_unavailable"
            if rng.random() < 0.5
            else "room_closed"
        )
        pool = teacher_ids if chosen_kind == "teacher_unavailable" else room_ids
        if not pool:
            continue
        entity_id = pool[int(rng.integers(0, len(pool)))]
        chosen_scope: DisruptionScope = scope or (
            "day"
            if rng.random() < 0.6
            else ("slots" if rng.random() < 0.75 else "week")
        )

        if chosen_scope == "week":
            disruption = (
                teacher_unavailable(problem.dataset, entity_id, whole_week=True)
                if chosen_kind == "teacher_unavailable"
                else room_closed(problem.dataset, entity_id, whole_week=True)
            )
        elif chosen_scope == "day":
            day = days[int(rng.integers(0, len(days)))]
            disruption = (
                teacher_unavailable(problem.dataset, entity_id, days=[day])
                if chosen_kind == "teacher_unavailable"
                else room_closed(problem.dataset, entity_id, days=[day])
            )
        else:
            day = days[int(rng.integers(0, len(days)))]
            length = 2 if rng.random() < 0.5 else 3
            length = min(length, slots_per_day)
            start = int(rng.integers(0, slots_per_day - length + 1))
            periods = list(range(start, start + length))
            disruption = (
                teacher_unavailable(
                    problem.dataset, entity_id, days=[day], periods=periods
                )
                if chosen_kind == "teacher_unavailable"
                else room_closed(
                    problem.dataset, entity_id, days=[day], periods=periods
                )
            )
        if any(slot >= total_slots for slot in disruption.slots):
            continue
        if preview_disruption(problem, solution, disruption).count > 0:
            return disruption

    raise RuntimeError("could not draw a non-empty random disruption")


__all__ = ["DisruptionKind", "DisruptionScope", "random_disruption"]
