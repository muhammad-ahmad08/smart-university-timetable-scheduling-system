"""Spec 7 experimental design invariants."""

from __future__ import annotations

from collections import defaultdict

import pytest

from timetabler.experiments.suites import (
    N_EVALS,
    N_SCENARIOS,
    T,
    T_SHORT,
    budget_params,
    e1_specs,
    e3_specs,
    e4_specs,
    e5_specs,
    e7_specs,
    e8_specs,
    e9_baseline_run_id,
    e9_scenarios,
    evals_budget,
    suite_specs,
    time_budget,
)
from timetabler.solvers import resolve_params, sa_resolve_params


def _twin_key(spec) -> tuple:
    return (
        spec.dataset_id,
        spec.seed,
        spec.weights_profile,
        tuple(sorted(spec.weight_multipliers.items())),
        spec.budget.mode,
        spec.budget.time_s,
        spec.budget.evals,
    )


def test_full_suite_counts_and_task_totals() -> None:
    assert len(e1_specs()) == 40
    assert len(e3_specs()) == 6
    assert len(e4_specs()) == 40
    assert len(e5_specs()) == 100
    assert len(e7_specs()) == 40
    assert len(e8_specs()) == 36
    assert len(e9_scenarios()) == N_SCENARIOS == 20
    all_specs = suite_specs("all")
    assert len(all_specs) == 40 + 6 + 40 + 100 + 40 + 36
    assert len(suite_specs("core")) == 40 + 6 + 40


def test_run_ids_are_unique_across_full_suite() -> None:
    ids = [spec.run_id for spec in suite_specs("all")]
    ids += [scenario.task_id for scenario in e9_scenarios()]
    for scenario in e9_scenarios():
        ids += [scenario.strategy_run_id(strategy) for strategy in (
            "repair", "full_resolve_warm", "full_resolve_cold"
        )]
    assert len(ids) == len(set(ids))
    assert all(run_id.startswith("exp-") for run_id in ids)


def test_ga_sa_twins_differ_only_by_algorithm_segment() -> None:
    for suite in ("e1", "e4", "e7"):
        specs = suite_specs(suite)
        grouped: dict[tuple, list] = defaultdict(list)
        for spec in specs:
            grouped[_twin_key(spec)].append(spec)
        for group in grouped.values():
            algorithms = sorted(spec.algorithm for spec in group)
            assert algorithms == ["ga", "sa"]
            ga, sa = (next(spec for spec in group if spec.algorithm == algorithm) for algorithm in ("ga", "sa"))
            assert ga.config_key == sa.config_key
            assert ga.run_id.replace("-ga-", "-sa-") == sa.run_id


def test_time_and_evals_ids_do_not_collide() -> None:
    ids = [spec.run_id for spec in e1_specs()]
    assert len(ids) == len(set(ids))
    assert any(spec.budget.mode == "time" for spec in e1_specs())
    assert any(spec.budget.mode == "evals" for spec in e1_specs())


def test_budget_blocks_disable_early_stopping() -> None:
    ga_time = budget_params("ga", time_budget(T))
    ga_evals = budget_params("ga", evals_budget())
    sa_time = budget_params("sa", time_budget(T))
    sa_evals = budget_params("sa", evals_budget())

    assert ga_time["generations"] == 100_000
    assert ga_time["stagnation_generations"] == 100_000
    assert ga_time["max_evaluations"] is None
    assert ga_time["time_budget_s"] == T

    assert ga_evals["max_evaluations"] == N_EVALS
    assert ga_evals["time_budget_s"] == 300.0

    assert sa_time["max_evaluations"] is None
    assert sa_time["max_iterations"] is None
    assert sa_time["stagnation_steps"] is None
    assert sa_time["time_budget_s"] == T

    assert sa_evals["max_evaluations"] == N_EVALS
    assert sa_evals["stagnation_steps"] is None


@pytest.mark.parametrize("suite", ["e1", "e3", "e4", "e5", "e7", "e8"])
def test_every_parameter_dict_resolves(suite: str) -> None:
    for spec in suite_specs(suite):
        merged = {**budget_params(spec.algorithm, spec.budget), **spec.params_overrides}
        resolver = resolve_params if spec.algorithm == "ga" else sa_resolve_params
        resolved = resolver(merged)
        assert resolved["time_budget_s"] == spec.budget.time_s


def test_e5_levels_include_default_controls() -> None:
    specs = e5_specs()
    ga = [spec for spec in specs if spec.algorithm == "ga"]
    sa = [spec for spec in specs if spec.algorithm == "sa"]
    assert len(ga) == 55 and len(sa) == 45
    assert any(spec.factor == "default" for spec in ga)
    assert any(spec.factor == "default" for spec in sa)

    ga_levels = {(spec.factor, spec.level) for spec in ga if spec.factor != "default"}
    assert ("population", "100") in ga_levels
    assert ("population", "200") in ga_levels
    assert ("p_m", "0.02") not in ga_levels
    assert ("repair_fraction", "0.5") not in ga_levels

    sa_levels = {(spec.factor, spec.level) for spec in sa if spec.factor != "default"}
    assert ("alpha", "0.99") in sa_levels
    assert ("alpha", "0.9995") in sa_levels
    assert ("t0_accept", "0.8") not in sa_levels
    assert ("max_reheats", "2") not in sa_levels


def test_e8_weight_combinations() -> None:
    specs = e8_specs()
    assert len(specs) == 36
    combos = {(spec.factor, tuple(sorted(spec.weight_multipliers.items()))) for spec in specs}
    assert ("s1_s3", (("S1", 0.25), ("S3", 0.25))) in combos
    assert ("s1_s3", (("S1", 4.0), ("S3", 4.0))) in combos
    assert ("s6", (("S6", 0.0),)) in combos
    assert ("s6", (("S6", 4.0),)) in combos


def test_stages_and_serial_timing_configs() -> None:
    for spec in suite_specs("all"):
        if spec.experiment == "e3":
            assert spec.stage == 2
            assert spec.config_key.startswith("timing-serial")
        else:
            assert spec.stage == 0
    assert all(scenario.stage == 1 for scenario in e9_scenarios())


def test_e9_reuses_e1_sa_baseline() -> None:
    baseline = e9_baseline_run_id()
    assert baseline == "exp-e1-sa-default-evals30000-base-s0"
    assert any(spec.run_id == baseline for spec in e1_specs())
    assert not any(spec.experiment == "e9" for spec in suite_specs("all"))


def test_short_budget_is_used_by_sweeps() -> None:
    assert all(spec.budget.time_s == T_SHORT for spec in e5_specs())
    assert all(spec.budget.time_s == T_SHORT for spec in e8_specs())
