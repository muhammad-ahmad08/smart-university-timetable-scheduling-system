"""Run registry and teacher fairness acceptance tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from timetabler.constraints import reweight
from timetabler.experiments import (
    dataset_fingerprint,
    fairness_summary,
    gini,
    list_runs,
    load_run,
    problem_dataset,
    save_run,
    save_repair_run,
    teacher_fairness,
)
from timetabler.model import random_solution
from timetabler.solvers import solve


def test_gini_known_values_and_empty() -> None:
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert gini([]) == 0.0


def test_registry_round_trip_snapshot_and_weight_fingerprint(tiny_problem, tmp_path: Path) -> None:
    problem = tiny_problem
    result = solve(problem, {"population": 4, "max_evaluations": 8, "time_budget_s": None}, seed=9)
    record = save_run(
        problem,
        result,
        source="gui",
        dataset_id="upload",
        weights_profile="balanced",
        runs_dir=tmp_path,
    )
    assert set(json.loads((tmp_path / f"{record.run_id}.json").read_text())) == set(record.__dict__)
    assert len(record.placements) == len(problem.events)
    assert record.history_file is not None
    assert len((tmp_path / record.history_file).read_text().splitlines()) <= 2001
    loaded_record, loaded_solution = load_run(record.run_id, problem, tmp_path)
    assert loaded_record.run_id == record.run_id
    assert loaded_solution.placements == result.best_solution.placements
    assert list_runs(tmp_path)[0].run_id == record.run_id

    reweighted = reweight(problem, {"S1": problem.config.weights["S1"] + 1.0})
    assert dataset_fingerprint(problem_dataset(reweighted)) != record.dataset_fingerprint
    with pytest.raises(ValueError, match="different dataset or weights"):
        load_run(record.run_id, reweighted, tmp_path)

    snapshot = tmp_path / "datasets" / record.dataset_fingerprint
    assert snapshot.is_dir()


def test_registry_skips_corrupt_records(tiny_problem, tmp_path: Path) -> None:
    (tmp_path / "corrupt.json").write_text("{broken", encoding="utf-8")
    result = solve(tiny_problem, {"population": 4, "max_evaluations": 8, "time_budget_s": None}, seed=2)
    saved = save_run(tiny_problem, result, source="gui", dataset_id="tiny", weights_profile="balanced", runs_dir=tmp_path)
    assert [record.run_id for record in list_runs(tmp_path)] == [saved.run_id]


def test_atomic_json_write_leaves_no_partial_record(tmp_path: Path, monkeypatch) -> None:
    from timetabler.experiments import registry

    target = tmp_path / "record.json"

    def fail_replace(_source, _destination):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(registry.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        registry._write_json_atomic(target, {"run_id": "test"})
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_save_repair_run_writes_id_placements(tiny_problem, tmp_path: Path) -> None:
    from timetabler.repair import repair, room_closed

    solution = random_solution(tiny_problem, seed=41)
    used = {
        (tiny_problem.room_ids[room_idx], slot)
        for idx, event in enumerate(tiny_problem.events)
        for start, room_idx in [solution.placements[idx]]
        for slot in range(start, start + event.duration)
    }
    room_id = tiny_problem.room_ids[0]
    slot = next(slot for slot in range(tiny_problem.config.total_slots) if (room_id, slot) not in used)
    day_idx, period = tiny_problem.config.day_period(slot)
    disruption = room_closed(
        tiny_problem.dataset,
        room_id,
        days=[tiny_problem.config.days[day_idx]],
        periods=[period],
    )
    result = repair(tiny_problem, solution, disruption, params={"max_level": 1}, seed=41)
    assert result.solution is not None
    record = save_repair_run(
        tiny_problem,
        result,
        algorithm="repair",
        dataset_id="tiny",
        weights_profile="balanced",
        runs_dir=tmp_path,
    )
    assert record.algorithm == "repair"
    assert record.history_file is None
    assert len(record.placements) == len(tiny_problem.events)


def test_fairness_summary_group_sums(tiny_problem) -> None:
    solution = random_solution(tiny_problem, seed=17)
    frame = teacher_fairness(tiny_problem, solution)
    summary = fairness_summary(frame)
    assert summary["overall"]["n"] == len(tiny_problem.teacher_ids)
    assert set(summary["by_rank"]) == {str(teacher.rank) for teacher in tiny_problem.dataset.teachers.values()}
    assert len(frame) == len(tiny_problem.teacher_ids)


def test_save_run_accepts_deterministic_id_and_extra(tiny_problem, tmp_path: Path) -> None:
    result = solve(tiny_problem, {"population": 4, "max_evaluations": 8}, seed=3)
    record = save_run(
        tiny_problem,
        result,
        source="experiment",
        dataset_id="tiny",
        weights_profile="balanced",
        runs_dir=tmp_path,
        run_id="exp-e1-ga-default-time60-tiny-s3",
        extra={"experiment": "e1", "config_key": "default-time60-tiny"},
    )
    assert record.run_id == "exp-e1-ga-default-time60-tiny-s3"
    assert record.extra["experiment"] == "e1"
    assert (tmp_path / f"{record.run_id}.json").is_file()
    assert (tmp_path / f"{record.run_id}.history.csv").is_file()


def test_shared_palette_matches_app_config() -> None:
    from app.config import ALGORITHM_COLORS, PALETTE
    from timetabler.experiments.style import ALGORITHM_COLORS as STYLE_ALGORITHM_COLORS
    from timetabler.experiments.style import PALETTE as STYLE_PALETTE

    assert ALGORITHM_COLORS == STYLE_ALGORITHM_COLORS
    assert PALETTE == STYLE_PALETTE
