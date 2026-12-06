"""Reusable deterministic fixtures for model and constraint tests."""

from __future__ import annotations

import pytest

from timetabler.data import Course, Dataset, Offering, Room, Section, Teacher, TimetableConfig, load_dataset
from timetabler.model import build_problem
from tests.helpers import feasibility_witness


@pytest.fixture
def tiny_dataset() -> Dataset:
    config = TimetableConfig()
    return Dataset(
        config=config,
        courses={
            "C-A": Course(course_id="C-A", title="A", credit_hours=1, type="lecture", weekly_contact_slots=1, session_pattern="1"),
            "C-B": Course(course_id="C-B", title="B", credit_hours=1, type="lecture", weekly_contact_slots=1, session_pattern="1"),
            "C-L": Course(course_id="C-L", title="Lab", credit_hours=3, type="lab", weekly_contact_slots=3, session_pattern="3"),
        },
        sections={
            "SEC-A": Section(section_id="SEC-A", program="CS", semester=5, size=25),
            "SEC-B": Section(section_id="SEC-B", program="CS", semester=5, size=25),
        },
        teachers={
            "T-A": Teacher(teacher_id="T-A", name="Teacher A"),
            "T-B": Teacher(teacher_id="T-B", name="Teacher B"),
        },
        rooms={
            "R-A": Room(room_id="R-A", type="lecture", capacity=30, building="Main"),
            "R-B": Room(room_id="R-B", type="lecture", capacity=55, building="Science"),
            "LAB": Room(room_id="LAB", type="lab", capacity=55, building="Science"),
        },
        offerings=[
            Offering(offering_id="O-A", course_id="C-A", section_ids=["SEC-A"], teacher_id="T-A"),
            Offering(offering_id="O-B", course_id="C-B", section_ids=["SEC-A"], teacher_id="T-A"),
            Offering(offering_id="O-L", course_id="C-L", section_ids=["SEC-B"], teacher_id="T-B"),
            Offering(offering_id="O-L2", course_id="C-L", section_ids=["SEC-B"], teacher_id="T-B"),
        ],
    )


@pytest.fixture
def tiny_problem(tiny_dataset):
    return build_problem(tiny_dataset)


@pytest.fixture(scope="session")
def base_problem():
    dataset, report = load_dataset("data/base")
    assert dataset is not None, report
    return build_problem(dataset)


@pytest.fixture(scope="session")
def near_feasible_solution(base_problem):
    result = feasibility_witness(base_problem, seed=2026, time_limit_seconds=60.0)
    assert result.solution is not None and result.hard_violations == 0
    return result.solution
