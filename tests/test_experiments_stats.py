"""Spec 7 pure statistics, curve and diagnosis tests."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as scipy_stats

from timetabler.experiments.analysis.curves import (
    BEST_KNOWN_GROUP_KEYS,
    aggregate,
    align,
    best_known_soft,
    median_ga_soft,
    pareto_front,
    time_to_5pct,
    time_to_thresholds,
)
from timetabler.experiments.analysis.diagnosis import (
    LAB_SMALL_DOMAIN,
    PEAK_CLASH_PERIODS,
    ROOM_CLASS_PRESSURE_THRESHOLD,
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
    assert result["method"] == "asymptotic"
    assert mann_whitney([1, 2, 3], [4, 5, 6])["method"] == "exact"
    assert mann_whitney([1, 2, 3], [1, 4, 5])["method"] == "asymptotic"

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


def test_best_known_isolated_by_experiment_config_and_weights() -> None:
    shared = {
        "dataset_id": "base",
        "budget_mode": "time",
        "weights_profile": "balanced",
        "weight_multipliers": "{}",
        "feasible": True,
    }
    rows = [
        {**shared, "experiment": "e1", "config_key": "default-time-base", "soft_total": 10.0, "algorithm": "ga"},
        {**shared, "experiment": "e1", "config_key": "default-time-base", "soft_total": 12.0, "algorithm": "sa"},
        {**shared, "experiment": "e5", "config_key": "alpha0.99-time-base", "soft_total": 1.0, "algorithm": "sa"},
        {**shared, "experiment": "e8", "config_key": "weight-s1x4-time-base", "soft_total": 2.0, "algorithm": "sa"},
    ]
    best = best_known_soft(rows, group_keys=BEST_KNOWN_GROUP_KEYS)
    ga_median = median_ga_soft(rows, group_keys=BEST_KNOWN_GROUP_KEYS)
    e1_key = ("base", "time", "balanced", "{}", "e1", "default-time-base")
    assert best[e1_key] == 10.0
    assert ga_median[e1_key] == 10.0
    assert best[("base", "time", "balanced", "{}", "e5", "alpha0.99-time-base")] == 1.0
    assert best[("base", "time", "balanced", "{}", "e8", "weight-s1x4-time-base")] == 2.0


def test_time_thresholds_and_ga_median_from_history() -> None:
    history = [
        {"elapsed_s": 0.0, "evaluations": 0, "best_hv": 1, "best_soft": 30.0},
        {"elapsed_s": 1.0, "evaluations": 10, "best_hv": 0, "best_soft": 15.0},
        {"elapsed_s": 2.0, "evaluations": 20, "best_hv": 0, "best_soft": 12.0},
        {"elapsed_s": 3.0, "evaluations": 30, "best_hv": 0, "best_soft": 10.4},
        {"elapsed_s": 4.0, "evaluations": 40, "best_hv": 0, "best_soft": 10.0},
    ]
    values = time_to_thresholds(history, best_known=10.0, ga_median=10.0)
    assert values == {
        "time_to_5pct_s": 3.0, "evals_to_5pct": 30,
        "time_to_10pct_s": 3.0, "evals_to_10pct": 30,
        "time_to_25pct_s": 2.0, "evals_to_25pct": 20,
        "time_to_50pct_s": 1.0, "evals_to_50pct": 10,
        "time_to_ga_median_s": 4.0, "evals_to_ga_median": 40,
    }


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
    room_pressure_features = {
        "shared_elective": False,
        "suitable_rooms": 8,
        "is_lab_block": False,
        "domain_size": 100,
        "teacher_availability_ratio": 3.0,
        "room_class_utilization": ROOM_CLASS_PRESSURE_THRESHOLD + 0.01,
        "clash_period_index": 0,
    }
    assert classify(room_pressure_features) == "room_class_pressure"
    peak_features = {
        **room_pressure_features,
        "room_class_utilization": ROOM_CLASS_PRESSURE_THRESHOLD,
        "clash_period_index": PEAK_CLASH_PERIODS[0],
    }
    assert classify(peak_features) == "peak_slot_clash"
    # Preserve the existing rule order: a room scarcity match precedes pressure.
    assert classify({**room_pressure_features, "suitable_rooms": ROOM_SCARCITY_MAX_ROOMS}) == "room_scarcity"
    features = diagnose_event(tiny_problem, tiny_problem.events[0].event_id)
    assert features["event_id"] == tiny_problem.events[0].event_id
    assert features["category"] in {
        "shared_elective_capacity",
        "lab_block_bottleneck",
        "tight_teacher_availability",
        "room_scarcity",
        "room_class_pressure",
        "peak_slot_clash",
        "other",
    }


def test_diagnosis_conflict_tables_count_room_classes_and_time_cells() -> None:
    import pandas as pd

    from timetabler.experiments.analysis.tables import (
        table_conflicts_by_day_period,
        table_conflicts_by_room_class,
    )

    diagnosis = pd.DataFrame(
        [
            {
                "room_type": "lecture", "capacity_class": "55", "room_class_utilization": 0.9375,
                "clash_day": "Mon", "clash_day_index": 0,
                "clash_period": "10:30-11:30", "clash_period_index": 2,
            },
            {
                "room_type": "lecture", "capacity_class": "30", "room_class_utilization": 0.9375,
                "clash_day": "Mon", "clash_day_index": 0,
                "clash_period": "10:30-11:30", "clash_period_index": 2,
            },
            {
                "room_type": "lab", "capacity_class": "55", "room_class_utilization": 0.4,
                "clash_day": "Tue", "clash_day_index": 1,
                "clash_period": "11:30-12:30", "clash_period_index": 3,
            },
        ]
    )
    room_table = table_conflicts_by_room_class(diagnosis)
    assert room_table.set_index(["room_type", "capacity_class"]).loc[("lecture", "55"), "n_conflicts"] == 1
    assert room_table.set_index(["room_type", "capacity_class"]).loc[("lab", "30"), "n_conflicts"] == 0
    day_period = table_conflicts_by_day_period(diagnosis)
    mon_peak = day_period[(day_period.day == "Mon") & (day_period.period == "10:30-11:30")]
    assert int(mon_peak.iloc[0].n_conflicts) == 2


def test_teacher_fairness_tests_use_one_mean_per_teacher() -> None:
    import pandas as pd

    from timetabler.experiments.analysis.summary import teacher_group_tests

    teachers = []
    for index in range(36):
        teachers.append(
            {
                "teacher_id": f"T{index:02d}",
                "rank": "junior" if index < 24 else "senior",
                "employment": "full_time" if index < 30 else "part_time",
                "mean_penalty": float(index),
                "n_runs": 40,
            }
        )
    tests = teacher_group_tests(pd.DataFrame(teachers))
    assert tests["rank"]["n_a"] == 24
    assert tests["rank"]["n_b"] == 12
    assert tests["employment"]["n_a"] == 30
    assert tests["employment"]["n_b"] == 6
    assert tests["rank"]["cliffs_delta"] == pytest.approx(-1.0)
