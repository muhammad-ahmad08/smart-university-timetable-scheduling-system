"""Spec 7 pure statistics, curve and diagnosis tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

from timetabler.experiments.analysis.curves import (
    aggregate,
    align,
    best_known_soft,
    pareto_front,
    time_to_5pct,
)
from timetabler.experiments.analysis.diagnosis import (
    LAB_SMALL_DOMAIN,
    ROOM_SCARCITY_MAX_ROOMS,
    SHARED_ELECTIVE_MAX_ROOMS,
    TIGHT_TEACHER_RATIO,
    classify,
    diagnose_event,
)
from timetabler.experiments.analysis.stats import (
    bootstrap_ci,
    cliffs_delta,
    delta_magnitude,
    holm,
    mann_whitney,
    summarize,
    wilcoxon_signed,
)


def test_summarize_known_values() -> None:
    values = summarize([1, 2, 3, 4])
    assert values["n"] == 4
    assert values["mean"] == pytest.approx(2.5)
    assert values["sd"] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert values["median"] == pytest.approx(2.5)
    assert values["q1"] == pytest.approx(1.75)
    assert values["q3"] == pytest.approx(3.25)
    assert values["min"] == 1
    assert values["max"] == 4
    assert summarize([])["n"] == 0


def test_mann_whitney_matches_scipy_and_cliffs_delta() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [2.0, 3.0, 4.0, 5.0, 6.0]
    expected = scipy_stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
    result = mann_whitney(a, b)
    assert result["U"] == pytest.approx(expected.statistic)
    assert result["p"] == pytest.approx(expected.pvalue)
    assert result["n_a"] == 5 and result["n_b"] == 5

    assert cliffs_delta([3, 4, 5], [1, 2, 0]) == pytest.approx(1.0)
    assert cliffs_delta([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert cliffs_delta([3, 4, 5], [1, 2, 0]) == pytest.approx(-cliffs_delta([1, 2, 0], [3, 4, 5]))
    assert mann_whitney([1, 1, 1], [1, 1, 1])["p"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("delta", "label"),
    [
        (0.0, "negligible"),
        (0.146, "negligible"),
        (0.147, "small"),
        (0.329, "small"),
        (0.33, "medium"),
        (0.473, "medium"),
        (0.474, "large"),
        (-0.9, "large"),
    ],
)
def test_delta_magnitude_thresholds(delta: float, label: str) -> None:
    assert delta_magnitude(delta) == label


def test_bootstrap_ci_reproducible_and_contains_shift() -> None:
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [6.0, 7.0, 8.0, 9.0, 10.0]
    assert bootstrap_ci(a, b, n_boot=500, seed=11) == bootstrap_ci(a, b, n_boot=500, seed=11)
    identical_lower, identical_upper = bootstrap_ci([1, 2, 3], [1, 2, 3], n_boot=500)
    assert identical_lower <= 0.0 <= identical_upper

    covered = 0
    for seed in range(200):
        lower, upper = bootstrap_ci(a, b, n_boot=1000, seed=seed)
        if lower <= 5.0 <= upper:
            covered += 1
    assert covered >= 180


def test_holm_textbook_example_and_monotonicity() -> None:
    adjusted = holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert all(0.0 <= value <= 1.0 for value in adjusted)
    ordered = holm([0.001, 0.008, 0.039, 0.041, 0.042])
    assert all(left <= right for left, right in zip(ordered, ordered[1:]))


def test_wilcoxon_handles_zero_differences() -> None:
    result = wilcoxon_signed([1, 2, 3], [1, 4, 5])
    assert result["n_eff"] == 2
    assert 0.0 <= result["p"] <= 1.0
    assert wilcoxon_signed([1, 2, 3], [1, 2, 3]) == {"statistic": 0.0, "p": 1.0, "n_eff": 0}


def test_history_alignment_and_aggregation() -> None:
    histories = [
        [
            {"evaluations": 0, "best_cost": 10.0},
            {"evaluations": 10, "best_cost": 8.0},
        ],
        [
            {"evaluations": 2, "best_cost": 20.0},
            {"evaluations": 12, "best_cost": 12.0},
        ],
    ]
    aligned = align(histories, "evaluations", [0, 5, 10, 15])
    assert aligned == [[10.0, 10.0, 8.0, 8.0], [20.0, 20.0, 20.0, 12.0]]
    summary = aggregate(aligned)
    assert summary["median"] == pytest.approx([15.0, 15.0, 14.0, 10.0])
    assert summary["min"] == pytest.approx([10.0, 10.0, 8.0, 8.0])
    assert summary["max"] == pytest.approx([20.0, 20.0, 20.0, 12.0])
    assert aggregate(align([histories[0]], "evaluations", [0, 100]))["median"] == [10.0, 8.0]


def test_time_to_5pct_and_censoring() -> None:
    rows = [
        {"elapsed_s": 1.0, "evaluations": 10, "best_hv": 1, "best_soft": 100.0},
        {"elapsed_s": 2.0, "evaluations": 20, "best_hv": 0, "best_soft": 12.0},
        {"elapsed_s": 3.0, "evaluations": 30, "best_hv": 0, "best_soft": 10.4},
    ]
    assert time_to_5pct(rows, 10.0) == {"time_to_5pct_s": 3.0, "evals_to_5pct": 30}
    assert time_to_5pct(rows[:2], 10.0) == {"time_to_5pct_s": None, "evals_to_5pct": None}
    best = best_known_soft(
        [
            {"dataset_id": "base", "budget_mode": "time", "feasible": True, "soft_total": 9.0},
            {"dataset_id": "base", "budget_mode": "time", "feasible": True, "soft_total": 8.0},
            {"dataset_id": "base", "budget_mode": "time", "feasible": False, "soft_total": 1.0},
        ]
    )
    assert best[("base", "time")] == 8.0


def test_pareto_front_ties_and_duplicates() -> None:
    points = [(1, 5), (2, 3), (3, 4), (4, 1), (2, 3)]
    assert pareto_front(points) == [0, 1, 3, 4]
    assert pareto_front([(1, 1), (1, 1)]) == [0, 1]
    assert pareto_front([(1, 5), (2, 6)], minimize=(False, False)) == [1]


def test_diagnosis_rule_order_and_features(tiny_problem) -> None:
    assert (
        classify(
            {
                "shared_elective": True,
                "suitable_rooms": SHARED_ELECTIVE_MAX_ROOMS,
                "is_lab_block": True,
                "domain_size": 1,
                "teacher_availability_ratio": 0.1,
            }
        )
        == "shared_elective_capacity"
    )
    assert (
        classify(
            {
                "shared_elective": False,
                "suitable_rooms": 20,
                "is_lab_block": True,
                "domain_size": LAB_SMALL_DOMAIN - 1,
                "teacher_availability_ratio": 0.1,
            }
        )
        == "lab_block_bottleneck"
    )
    assert (
        classify(
            {
                "shared_elective": False,
                "suitable_rooms": 20,
                "is_lab_block": False,
                "domain_size": 100,
                "teacher_availability_ratio": TIGHT_TEACHER_RATIO - 0.1,
            }
        )
        == "tight_teacher_availability"
    )
    assert (
        classify(
            {
                "shared_elective": False,
                "suitable_rooms": ROOM_SCARCITY_MAX_ROOMS,
                "is_lab_block": False,
                "domain_size": 100,
                "teacher_availability_ratio": 10.0,
            }
        )
        == "room_scarcity"
    )
    assert (
        classify(
            {
                "shared_elective": False,
                "suitable_rooms": 20,
                "is_lab_block": False,
                "domain_size": 100,
                "teacher_availability_ratio": 10.0,
            }
        )
        == "other"
    )
    features = diagnose_event(tiny_problem, tiny_problem.events[0].event_id)
    assert features["event_id"] == tiny_problem.events[0].event_id
    assert features["category"] in {
        "shared_elective_capacity",
        "lab_block_bottleneck",
        "tight_teacher_availability",
        "room_scarcity",
        "other",
    }
