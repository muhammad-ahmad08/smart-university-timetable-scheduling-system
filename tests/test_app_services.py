"""Fast tests for Spec 6 services without browser interaction."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from app.services.data_service import load_uploads, load_zip, teacher_load_table
from app.services.solve_service import (
    PARAM_SPECS,
    RunController,
    RunManager,
    RunRequest,
    RunStatus,
    build_params,
    default_params,
)
from app.services.view_service import (
    build_grid,
    export_full_csv,
    export_zip_by_entity,
    render_grid_pdf,
    render_grid_png,
    verification_badge,
)
from timetabler.model import random_solution, verify


def test_params_cover_defaults_and_budget_mode(tiny_problem) -> None:
    for algorithm in ("ga", "sa"):
        assert set(default_params(algorithm)) == {spec.key for spec in PARAM_SPECS[algorithm]}
    sa = build_params("sa", {"budget_mode": "evaluations", "budget_value": 100, "max_evaluations": 75000}, hosted=False)
    assert sa["max_evaluations"] == 100
    assert sa["time_budget_s"] is None
    assert sa["max_iterations"] is None
    hosted = build_params("ga", {"budget_mode": "wall", "budget_value": 999}, hosted=True)
    assert hosted["time_budget_s"] <= 60.0


def test_run_controller_sync_and_async(tiny_problem) -> None:
    params = {"population": 4, "max_evaluations": 8, "time_budget_s": None}
    sync = RunController(tiny_problem, RunRequest("ga", params, 3, "balanced", "test"), sync=True)
    sync.start()
    assert sync.status == RunStatus.FINISHED
    assert sync.result is not None and sync.result.verification.is_feasible is not None

    async_controller = RunController(tiny_problem, RunRequest("ga", params, 4, "balanced", "test"))
    async_controller.start()
    async_controller.join(timeout=20)
    assert async_controller.status == RunStatus.FINISHED
    assert async_controller.result is not None


def test_run_manager_gates_concurrency() -> None:
    manager = RunManager()
    assert manager.try_acquire("one")
    assert not manager.try_acquire("two")
    manager.release("one")
    assert manager.try_acquire("two")


def test_uploads_zip_bomb_and_traversal_are_safe(tmp_path: Path, tiny_dataset, monkeypatch) -> None:
    # An unknown traversal entry is ignored and never extracted.
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("../outside.txt", "should not be written")
        archive.writestr("nested/../../outside.csv", "also ignored")
        archive.writestr("courses.csv", "course_id,title\n")
    outcome = load_zip(archive_bytes.getvalue(), max_uncompressed_bytes=10_000)
    assert outcome.error is None
    assert {"../outside.txt", "nested/../../outside.csv"}.issubset(set(outcome.ignored_files))
    assert not (tmp_path.parent / "outside.txt").exists()

    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("courses.csv", "x" * 100_000)
    rejected = load_zip(bomb.getvalue(), max_uncompressed_bytes=100)
    assert rejected.error and "uncompressed ZIP" in rejected.error

    malformed = load_uploads({"courses.csv": b""})
    assert malformed.error is None
    assert malformed.report is not None
    assert malformed.report.error_count > 0

    duplicate = io.BytesIO()
    with zipfile.ZipFile(duplicate, "w") as archive:
        archive.writestr("a/courses.csv", "one")
        archive.writestr("b/courses.csv", "two")
    rejected_duplicate = load_zip(duplicate.getvalue())
    assert rejected_duplicate.error and "duplicate" in rejected_duplicate.error


def test_teacher_load_matches_loader_overload_codes(base_problem) -> None:
    frame = teacher_load_table(base_problem.dataset)
    overloaded = set(frame.loc[frame.demanded > frame.available, "teacher_id"])
    expected = {
        issue.entity_id
        for issue in __import__("timetabler.data", fromlist=["validate_dataset"]).validate_dataset(base_problem.dataset).issues
        if issue.code == "E_TEACHER_OVERLOAD"
    }
    assert overloaded == expected


def test_view_grid_exports_and_verified_badge(tiny_problem) -> None:
    solution = random_solution(tiny_problem, seed=23)
    report = verify(tiny_problem, solution)
    badge = verification_badge(report, tiny_problem)
    assert badge.verified is report.is_feasible
    grid = build_grid(tiny_problem, solution, "section", tiny_problem.section_ids[0])
    assert grid.cells
    csv_text = export_full_csv(tiny_problem, solution)
    assert csv_text.startswith("\ufeffevent_id,offering_id")
    assert len(csv_text.splitlines()) == len(tiny_problem.events) + 1
    with zipfile.ZipFile(io.BytesIO(export_zip_by_entity(tiny_problem, solution, "section"))) as archive:
        assert len(archive.namelist()) == len(tiny_problem.section_ids)
    assert render_grid_png(grid).startswith(b"\x89PNG")
    assert render_grid_pdf(grid).startswith(b"%PDF")


def test_html_escapes_dynamic_fields(tiny_problem) -> None:
    from app.components import render_grid_html
    from dataclasses import replace
    from app.services.view_service import CellEntry, GridModel
    import streamlit as st

    entry = CellEntry("e", "<script>", "<script>", 'A"&', "R<&", ("S",), "lecture", 1, False, False, '<script title="x">')
    grid = GridModel("section", "S", ("Mon",), ("P1",), {(0, 0): [entry]}, {}, frozenset())
    markup = render_grid_html(grid)
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup
