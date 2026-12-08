"""Immutable timetable versions and independent solution diffing."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence

from timetabler.model import Placement, Problem, Solution

from .disruption import Disruption
from .perturbation import event_delta

if TYPE_CHECKING:
    from .repair import RepairResult

ChangeKind = Literal["room", "slot_same_day", "day"]
ChangeLevel = Literal[1, 2, 3]
ChangeReason = Literal["directly_hit", "ejected_blocker", "neighbourhood_reopt"]

DIFF_COLUMNS = (
    "event_id",
    "course_id",
    "sections",
    "teacher_id",
    "old_day",
    "old_period",
    "old_room",
    "new_day",
    "new_period",
    "new_room",
    "change_kind",
    "delta",
    "level",
    "reason",
)


@dataclass(frozen=True)
class EventChange:
    """One event whose placement differs between two timetable versions.

    Course/section/teacher metadata is included so the CSV exporter can be a
    pure function of the change list while still using the fixed Spec 5
    columns.  ``level`` and ``reason`` have deterministic defaults so
    ``diff_solutions`` can serve as an independent structural oracle; repair
    overlays the level/reason it actually achieved.
    """

    event_id: str
    old: Placement
    new: Placement
    old_day: str
    old_period: int
    new_day: str
    new_period: int
    old_room_id: str
    new_room_id: str
    kind: ChangeKind
    delta: int
    level: ChangeLevel = 1
    reason: ChangeReason = "directly_hit"
    course_id: str = ""
    teacher_id: str = ""
    sections: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimetableVersion:
    """One immutable snapshot in the version history."""

    version: int
    label: str
    problem: Problem
    solution: Solution
    parent: int | None
    disruption: Disruption | None
    repair_summary: dict | None


def diff_solutions(
    old_problem: Problem,
    old: Solution,
    new_problem: Problem,
    new: Solution,
) -> list[EventChange]:
    """Return the exact event-level difference, independently of repair state."""

    changes: list[EventChange] = []
    for event in new_problem.events:
        if event.event_id not in old_problem.event_index:
            raise ValueError(f"event {event.event_id!r} is missing from the old problem")
        old_index = old_problem.event_index[event.event_id]
        new_index = new_problem.event_index[event.event_id]
        old_placement = tuple(old.placements[old_index])
        new_placement = tuple(new.placements[new_index])
        if old_placement == new_placement:
            continue
        old_day_index, old_period = old_problem.config.day_period(old_placement[0])
        new_day_index, new_period = new_problem.config.day_period(new_placement[0])
        if old_placement[0] == new_placement[0]:
            kind: ChangeKind = "room"
        elif old_day_index == new_day_index:
            kind = "slot_same_day"
        else:
            kind = "day"
        changes.append(
            EventChange(
                event_id=event.event_id,
                old=old_placement,
                new=new_placement,
                old_day=old_problem.config.days[old_day_index],
                old_period=old_period,
                new_day=new_problem.config.days[new_day_index],
                new_period=new_period,
                old_room_id=old_problem.room_ids[old_placement[1]],
                new_room_id=new_problem.room_ids[new_placement[1]],
                kind=kind,
                delta=event_delta(new_problem, new_index, old_placement, new_placement),
                course_id=event.course_id,
                teacher_id=event.teacher_id,
                sections=tuple(event.section_ids),
            )
        )
    return sorted(changes, key=lambda change: change.event_id)


def diff_rows(changes: Sequence[EventChange]) -> list[dict[str, str | int]]:
    """Render changes with the fixed column order used by the CSV export."""

    return [
        {
            "event_id": change.event_id,
            "course_id": change.course_id,
            "sections": ",".join(change.sections),
            "teacher_id": change.teacher_id,
            "old_day": change.old_day,
            "old_period": change.old_period,
            "old_room": change.old_room_id,
            "new_day": change.new_day,
            "new_period": change.new_period,
            "new_room": change.new_room_id,
            "change_kind": change.kind,
            "delta": change.delta,
            "level": change.level,
            "reason": change.reason,
        }
        for change in changes
    ]


def diff_to_csv(changes: Sequence[EventChange]) -> str:
    """Serialise changes to deterministic CSV with the fixed column order."""

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=DIFF_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in diff_rows(changes):
        writer.writerow(row)
    return output.getvalue()


class VersionStore:
    """Apply/undo/redo immutable timetable versions for the GUI.

    Version numbers increase monotonically and are never reused.  Applying a
    new result after an undo truncates the redo tail, which is logged as a Spec
    5 decision; keeping the old numbers visible in labels prevents ambiguity.
    """

    def __init__(self, problem: Problem, solution: Solution, label: str = "v0 baseline") -> None:
        self._versions: list[TimetableVersion] = [
            TimetableVersion(
                version=0,
                label=label,
                problem=problem,
                solution=solution.clone(),
                parent=None,
                disruption=None,
                repair_summary=None,
            )
        ]
        self._index = 0
        self._next_version = 1

    @property
    def current(self) -> TimetableVersion:
        return self._versions[self._index]

    def history(self) -> list[TimetableVersion]:
        return list(self._versions)

    def apply(self, result: "RepairResult") -> TimetableVersion:
        if result.status not in {"repaired", "no_op"}:
            raise ValueError(f"only repaired/no_op results can be applied, got {result.status!r}")
        if result.new_problem is None or result.solution is None:
            raise ValueError("repair result has no new problem or solution")
        if self._index + 1 < len(self._versions):
            del self._versions[self._index + 1 :]
        version = TimetableVersion(
            version=self._next_version,
            label=f"v{self._next_version} after: {result.disruption.label}",
            problem=result.new_problem,
            solution=result.solution.clone(),
            parent=self.current.version,
            disruption=result.disruption,
            repair_summary=result.to_dict(),
        )
        self._next_version += 1
        self._versions.append(version)
        self._index = len(self._versions) - 1
        return version

    def undo(self) -> TimetableVersion | None:
        if self._index == 0:
            return None
        self._index -= 1
        return self.current

    def redo(self) -> TimetableVersion | None:
        if self._index + 1 >= len(self._versions):
            return None
        self._index += 1
        return self.current


__all__ = [
    "DIFF_COLUMNS",
    "EventChange",
    "TimetableVersion",
    "VersionStore",
    "diff_rows",
    "diff_solutions",
    "diff_to_csv",
]
