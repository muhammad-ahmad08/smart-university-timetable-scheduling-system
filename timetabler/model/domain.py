"""Precomputation and diagnostics for event placement domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from timetabler.data import Dataset
    from .events import Event
    from .problem import Problem


@dataclass(frozen=True)
class DomainExplanation:
    """Counts of candidates removed by each domain filter."""

    event_id: str
    total_candidates: int
    removed_by: dict[str, int]
    removed_independently: dict[str, int]
    remaining: int


class EmptyDomainError(ValueError):
    """Raised when an event has no legal placement in a built problem.

    ``events`` and ``explanations`` are exposed so the repair engine can turn
    an infeasible disruption into actionable per-event filter counts without
    re-running the domain diagnostics.
    """

    def __init__(
        self,
        message: str,
        *,
        events: list[str] | None = None,
        explanations: list[DomainExplanation] | None = None,
    ) -> None:
        super().__init__(message)
        self.events = list(events or [])
        self.explanations = list(explanations or [])


_FILTERS = ("day_boundary", "teacher_availability", "room_type", "capacity", "room_closures", "friday_break", "H10")


def _candidate_results(dataset: Dataset, event: Event, hard_rules: tuple[Any, ...], problem=None):
    """Yield candidate and per-filter validity in the documented filter order."""

    config = dataset.config
    rooms = sorted(dataset.rooms.values(), key=lambda room: room.room_id)
    room_index = {room.room_id: index for index, room in enumerate(rooms)}
    for start in range(config.total_slots):
        period = start % config.slots_per_day
        in_bounds = start + event.duration <= config.total_slots
        day_ok = in_bounds and period + event.duration <= config.slots_per_day
        slots = range(start, start + event.duration) if in_bounds else ()
        teacher_ok = in_bounds and all(
            dataset.status_for(event.teacher_id, slot) != "blocked" for slot in slots
        )
        for room in rooms:
            room_type_ok = room.type == event.room_type
            capacity_ok = room.capacity >= event.audience_size
            closure_ok = in_bounds and all(slot not in room.closed_slots for slot in slots)
            friday_ok = (
                not config.friday_break_is_hard
                or (in_bounds and all(slot not in config.friday_break_slots for slot in slots))
            )
            rule_ok = all(
                rule.placement_ok(problem, event, start, room_index[room.room_id])
                for rule in hard_rules
            )
            yield (start, room.room_id), (
                day_ok,
                teacher_ok,
                room_type_ok,
                capacity_ok,
                closure_ok,
                friday_ok,
                rule_ok,
            )


def precompute_domains(dataset: Dataset, events: tuple[Event, ...], room_ids: tuple[str, ...], hard_rules=(), problem=None):
    """Return sorted event domains, applying cheap deterministic filters first."""

    domains: dict[str, tuple[tuple[int, int], ...]] = {}
    for event in events:
        legal: list[tuple[int, int]] = []
        for (start, room_id), validity in _candidate_results(dataset, event, hard_rules, problem):
            if all(validity):
                legal.append((start, room_ids.index(room_id)))
        domains[event.event_id] = tuple(sorted(legal))
    empty = [event.event_id for event in events if not domains[event.event_id]]
    if empty:
        explanations = [
            explain_domain(problem or dataset, event_id, events=events, hard_rules=hard_rules)
            for event_id in empty
        ]
        raise EmptyDomainError(
            "events have empty placement domains: "
            + ", ".join(
                f"{event_id}: {explanation}"
                for event_id, explanation in zip(empty, explanations)
            ),
            events=empty,
            explanations=explanations,
        )
    return domains


def explain_domain(problem_or_dataset, event_id: str, *, events=None, hard_rules=()) -> DomainExplanation:
    """Explain candidate filtering either from a Problem or an unbuilt Dataset."""

    if hasattr(problem_or_dataset, "dataset"):
        problem = problem_or_dataset
        dataset = problem.dataset
        event_map = getattr(problem, "event_by_id", {item.event_id: item for item in events or ()})
        event = event_map[event_id]
        hard_rules = getattr(problem, "hard_rules", hard_rules)
    else:
        dataset = problem_or_dataset
        event = next(item for item in events or () if item.event_id == event_id)
    removed_by = {name: 0 for name in _FILTERS}
    removed_independently = {name: 0 for name in _FILTERS}
    total = dataset.config.total_slots * len(dataset.rooms)
    remaining = 0
    context = problem_or_dataset if hasattr(problem_or_dataset, "dataset") else None
    for _, validity in _candidate_results(dataset, event, hard_rules, context):
        names = [name for name, okay in zip(_FILTERS, validity) if not okay]
        for name in names:
            removed_independently[name] += 1
        survived = True
        for name, okay in zip(_FILTERS, validity):
            if survived and not okay:
                removed_by[name] += 1
            survived = survived and okay
        remaining += int(survived)
    return DomainExplanation(event_id, total, removed_by, removed_independently, remaining)


def most_constrained_order(problem: Problem) -> list[int]:
    """Order events by tightest domain, then duration, audience and id."""

    return sorted(
        range(len(problem.events)),
        key=lambda i: (
            len(problem.domains[problem.events[i].event_id]),
            -problem.events[i].duration,
            -problem.events[i].audience_size,
            problem.events[i].event_id,
        ),
    )
