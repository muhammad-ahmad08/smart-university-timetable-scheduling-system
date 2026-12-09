"""Spec 7 experiment definitions: pure data, no I/O and no solver imports.

The suite builders are the single place where the experimental design is
declared.  Counts, seeds, budgets and the GA/SA fair-comparison invariants are
tested here before any compute is spent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SEEDS: tuple[int, ...] = tuple(range(10))
SHORT_SEEDS: tuple[int, ...] = tuple(range(5))
TRADE_OFF_SEEDS: tuple[int, ...] = tuple(range(3))
N_SCENARIOS = 20

T = 60.0
T_SHORT = 30.0
N_EVALS = 30_000
RESOLVE_EVALS = 20_000
EVAL_SAFETY_CAP_S = 300.0

STRESS_BASE_TIME = 5.0
STRESS_SCALE_TIME = 10.0

DATASETS = ("base", "scaled_50", "scaled_150")


@dataclass(frozen=True)
class BudgetSpec:
    """One equal-budget comparison point."""

    mode: Literal["time", "evals"]
    time_s: float | None
    evals: int | None


@dataclass(frozen=True)
class RunSpec:
    """One solve task in the experiment plan."""

    experiment: str
    config_key: str
    task: Literal["solve", "repair"]
    algorithm: Literal["ga", "sa"]
    dataset_id: str
    seed: int
    budget: BudgetSpec
    params_overrides: dict[str, Any] = field(default_factory=dict)
    weights_profile: str = "balanced"
    weight_multipliers: dict[str, float] = field(default_factory=dict)
    stress: bool = False
    stage: int = 0
    factor: str = ""
    level: str = ""

    @property
    def run_id(self) -> str:
        """Deterministic id used by resume, records and results rows."""

        return f"exp-{self.experiment}-{self.algorithm}-{self.config_key}-s{self.seed}"


@dataclass(frozen=True)
class ScenarioSpec:
    """One E9 disruption scenario and the three strategies run on it."""

    scenario: int
    scenario_seed: int
    kind: Literal["teacher_unavailable", "room_closed"]
    stage: int = 1

    @property
    def task_id(self) -> str:
        return f"exp-e9-scenario{self.scenario}-{self.kind}-s{self.scenario_seed}"

    def strategy_run_id(self, strategy: str) -> str:
        return f"{self.task_id}-{strategy}"


def time_budget(seconds: float = T) -> BudgetSpec:
    return BudgetSpec(mode="time", time_s=float(seconds), evals=None)


def evals_budget(evals: int = N_EVALS) -> BudgetSpec:
    return BudgetSpec(mode="evals", time_s=EVAL_SAFETY_CAP_S, evals=int(evals))


def budget_params(algorithm: Literal["ga", "sa"], budget: BudgetSpec) -> dict[str, Any]:
    """Return the budget block that is merged over solver defaults."""

    if algorithm == "ga":
        block: dict[str, Any] = {
            "generations": 100_000,
            "stagnation_generations": 100_000,
        }
        if budget.mode == "time":
            block.update(time_budget_s=budget.time_s, max_evaluations=None)
        else:
            block.update(time_budget_s=budget.time_s, max_evaluations=budget.evals)
        return block
    block = {
        "stagnation_steps": None,
    }
    if budget.mode == "time":
        block.update(time_budget_s=budget.time_s, max_evaluations=None, max_iterations=None)
    else:
        block.update(time_budget_s=budget.time_s, max_evaluations=budget.evals, max_iterations=None)
    return block


def _spec(
    experiment: str,
    config_key: str,
    algorithm: Literal["ga", "sa"],
    dataset_id: str,
    seed: int,
    budget: BudgetSpec,
    *,
    params_overrides: dict[str, Any] | None = None,
    weights_profile: str = "balanced",
    weight_multipliers: dict[str, float] | None = None,
    stress: bool = False,
    stage: int = 0,
    factor: str = "",
    level: str = "",
) -> RunSpec:
    return RunSpec(
        experiment=experiment,
        config_key=config_key,
        task="solve",
        algorithm=algorithm,
        dataset_id=dataset_id,
        seed=int(seed),
        budget=budget,
        params_overrides=dict(params_overrides or {}),
        weights_profile=weights_profile,
        weight_multipliers=dict(weight_multipliers or {}),
        stress=stress,
        stage=stage,
        factor=factor,
        level=level,
    )


def _mode_key(budget: BudgetSpec) -> str:
    if budget.mode == "time":
        return f"time{int(budget.time_s or 0)}"
    return f"evals{int(budget.evals or 0)}"


def e1_specs(*, time_s: float = T, evals: int = N_EVALS) -> list[RunSpec]:
    specs: list[RunSpec] = []
    modes = (("time", time_budget(time_s)), ("evals", evals_budget(evals)))
    for mode_name, budget in modes:
        config_key = f"default-{_mode_key(budget)}-base"
        for algorithm in ("ga", "sa"):
            for seed in SEEDS:
                specs.append(_spec("e1", config_key, algorithm, "base", seed, budget))
    return specs


def e3_specs(*, time_s: float = T) -> list[RunSpec]:
    """Serial timing check, deliberately a separate stage-2 configuration."""

    specs: list[RunSpec] = []
    budget = time_budget(time_s)
    config_key = f"timing-serial-{_mode_key(budget)}-base"
    for algorithm in ("ga", "sa"):
        for seed in range(3):
            specs.append(
                _spec("e3", config_key, algorithm, "base", seed, budget, stage=2)
            )
    return specs


def e4_specs(*, evals: int = N_EVALS) -> list[RunSpec]:
    specs: list[RunSpec] = []
    budget = evals_budget(evals)
    config_key_prefix = f"default-{_mode_key(budget)}"
    for dataset_id in ("scaled_50", "scaled_150"):
        for algorithm in ("ga", "sa"):
            for seed in SEEDS:
                specs.append(
                    _spec(
                        "e4",
                        f"{config_key_prefix}-{dataset_id}",
                        algorithm,
                        dataset_id,
                        seed,
                        budget,
                    )
                )
    return specs


def e5_specs(*, time_s: float = T_SHORT) -> list[RunSpec]:
    """One-factor-at-a-time, with one shared default control per algorithm."""

    specs: list[RunSpec] = []
    budget = time_budget(time_s)
    suffix = f"{_mode_key(budget)}-base"

    for algorithm in ("ga", "sa"):
        for seed in SHORT_SEEDS:
            specs.append(
                _spec(
                    "e5",
                    f"default-{suffix}",
                    algorithm,
                    "base",
                    seed,
                    budget,
                    factor="default",
                    level="default",
                )
            )

    ga_levels: tuple[tuple[str, dict[str, Any], str], ...] = (
        ("population", {"population": 100}, "100"),
        ("population", {"population": 200}, "200"),
        ("p_m", {"p_m": 0.005}, "0.005"),
        ("p_m", {"p_m": 0.05}, "0.05"),
        ("p_c", {"p_c": 0.6}, "0.6"),
        ("p_c", {"p_c": 0.95}, "0.95"),
        ("repair_fraction", {"repair_fraction": 0.0}, "0"),
        ("repair_fraction", {"repair_fraction": 0.25}, "0.25"),
        ("elite_frac", {"elite_frac": 0.0}, "0"),
        ("selection", {"selection": "roulette"}, "roulette"),
    )
    key_prefix = {
        "population": "pop",
        "p_m": "pm",
        "p_c": "pc",
        "repair_fraction": "repair",
        "elite_frac": "elite",
        "selection": "",
    }
    for factor, override, level in ga_levels:
        config_key = f"{key_prefix[factor]}{level}-{suffix}"
        for seed in SHORT_SEEDS:
            specs.append(
                _spec(
                    "e5",
                    config_key,
                    "ga",
                    "base",
                    seed,
                    budget,
                    params_overrides=override,
                    factor=factor,
                    level=level,
                )
            )

    sa_levels: tuple[tuple[str, dict[str, Any], str], ...] = (
        ("alpha", {"cooling": "geometric", "alpha": 0.99}, "0.99"),
        ("alpha", {"cooling": "geometric", "alpha": 0.995}, "0.995"),
        ("alpha", {"cooling": "geometric", "alpha": 0.999}, "0.999"),
        ("alpha", {"cooling": "geometric", "alpha": 0.9995}, "0.9995"),
        ("t0_accept", {"t0_accept": 0.3}, "0.3"),
        ("t0_accept", {"t0_accept": 0.95}, "0.95"),
        ("conflict_bias_q", {"conflict_bias_q": 0.0}, "0"),
        ("max_reheats", {"max_reheats": 0}, "0"),
    )
    for factor, override, level in sa_levels:
        config_key = f"{factor}{level}-{suffix}"
        for seed in SHORT_SEEDS:
            specs.append(
                _spec(
                    "e5",
                    config_key,
                    "sa",
                    "base",
                    seed,
                    budget,
                    params_overrides=override,
                    factor=factor,
                    level=level,
                )
            )
    return specs


def e7_specs(
    *,
    base_time: float = STRESS_BASE_TIME,
    scale_time: float = STRESS_SCALE_TIME,
) -> list[RunSpec]:
    specs: list[RunSpec] = []
    configs = (
        ("base", time_budget(base_time)),
        ("scaled_150", time_budget(scale_time)),
    )
    for dataset_id, budget in configs:
        config_key = f"stress-{_mode_key(budget)}-{dataset_id}"
        for algorithm in ("ga", "sa"):
            for seed in SEEDS:
                specs.append(
                    _spec(
                        "e7",
                        config_key,
                        algorithm,
                        dataset_id,
                        seed,
                        budget,
                        stress=True,
                    )
                )
    return specs


def e8_specs(*, time_s: float = T_SHORT) -> list[RunSpec]:
    specs: list[RunSpec] = []
    budget = time_budget(time_s)
    suffix = f"{_mode_key(budget)}-base"
    for s1 in (0.25, 1.0, 4.0):
        for s3 in (0.25, 1.0, 4.0):
            multipliers = {"S1": s1, "S3": s3}
            config_key = f"w_s1x{s1}_s3x{s3}-{suffix}"
            for seed in TRADE_OFF_SEEDS:
                specs.append(
                    _spec(
                        "e8",
                        config_key,
                        "sa",
                        "base",
                        seed,
                        budget,
                        weight_multipliers=multipliers,
                        factor="s1_s3",
                        level=f"s1x{s1}_s3x{s3}",
                    )
                )
    for s6 in (0.0, 0.25, 4.0):
        multipliers = {"S6": s6}
        config_key = f"w_s6x{s6}-{suffix}"
        for seed in TRADE_OFF_SEEDS:
            specs.append(
                _spec(
                    "e8",
                    config_key,
                    "sa",
                    "base",
                    seed,
                    budget,
                    weight_multipliers=multipliers,
                    factor="s6",
                    level=f"s6x{s6}",
                )
            )
    return specs


def e9_baseline_run_id() -> str:
    """E9 reuses the E1 SA evals-mode seed-0 baseline (no duplicate run)."""

    budget = evals_budget()
    config_key = f"default-{_mode_key(budget)}-base"
    return f"exp-e1-sa-{config_key}-s0"


def e9_scenarios() -> list[ScenarioSpec]:
    scenarios: list[ScenarioSpec] = []
    for index in range(N_SCENARIOS):
        kind: Literal["teacher_unavailable", "room_closed"] = (
            "teacher_unavailable" if index < N_SCENARIOS // 2 else "room_closed"
        )
        scenarios.append(ScenarioSpec(scenario=index, scenario_seed=index, kind=kind))
    return scenarios


def smoke_specs() -> list[RunSpec]:
    """Tiny end-to-end plan: scaled_50, two seeds, 3 s / 2,000 evaluations."""

    specs: list[RunSpec] = []
    time_spec = time_budget(3.0)
    eval_spec = evals_budget(2000)
    for budget in (time_spec, eval_spec):
        for algorithm in ("ga", "sa"):
            for seed in (0, 1):
                specs.append(
                    _spec(
                        "e1",
                        f"default-{_mode_key(budget)}-scaled_50",
                        algorithm,
                        "scaled_50",
                        seed,
                        budget,
                    )
                )
    stress_budget = time_budget(1.0)
    for algorithm in ("ga", "sa"):
        specs.append(
            _spec(
                "e7",
                f"stress-{_mode_key(stress_budget)}-scaled_50",
                algorithm,
                "scaled_50",
                0,
                stress_budget,
                stress=True,
            )
        )
    return specs


def smoke_baseline_run_id() -> str:
    return f"exp-e1-sa-default-{_mode_key(evals_budget(2000))}-scaled_50-s0"


def smoke_scenarios() -> list[ScenarioSpec]:
    return e9_scenarios()[:2]



def suite_specs(
    suite: str,
    *,
    time_s: float = T,
    short_time_s: float = T_SHORT,
    evals: int = N_EVALS,
    base_time: float = STRESS_BASE_TIME,
    scale_time: float = STRESS_SCALE_TIME,
) -> list[RunSpec]:
    """Expand a suite name into solve specs (E9 scenarios are returned separately)."""

    name = suite.lower()
    builders = {
        "e1": lambda: e1_specs(time_s=time_s, evals=evals),
        "e2": lambda: [],
        "e3": lambda: e3_specs(time_s=time_s),
        "e4": lambda: e4_specs(evals=evals),
        "e5": lambda: e5_specs(time_s=short_time_s),
        "e6": lambda: [],
        "e7": lambda: e7_specs(base_time=base_time, scale_time=scale_time),
        "e8": lambda: e8_specs(time_s=short_time_s),
        "e9": lambda: [],
        "core": lambda: [
            *e1_specs(time_s=time_s, evals=evals),
            *e3_specs(time_s=time_s),
            *e4_specs(evals=evals),
        ],
        "all": lambda: [
            *e1_specs(time_s=time_s, evals=evals),
            *e3_specs(time_s=time_s),
            *e4_specs(evals=evals),
            *e5_specs(time_s=short_time_s),
            *e7_specs(base_time=base_time, scale_time=scale_time),
            *e8_specs(time_s=short_time_s),
        ],
    }
    if name not in builders:
        raise ValueError(f"unknown suite {suite!r}")
    return builders[name]()


__all__ = [
    "BudgetSpec",
    "DATASETS",
    "EVAL_SAFETY_CAP_S",
    "N_EVALS",
    "N_SCENARIOS",
    "RESOLVE_EVALS",
    "RunSpec",
    "SEEDS",
    "SHORT_SEEDS",
    "ScenarioSpec",
    "STRESS_BASE_TIME",
    "STRESS_SCALE_TIME",
    "T",
    "T_SHORT",
    "TRADE_OFF_SEEDS",
    "budget_params",
    "e1_specs",
    "e3_specs",
    "e4_specs",
    "e5_specs",
    "e7_specs",
    "e8_specs",
    "e9_baseline_run_id",
    "e9_scenarios",
    "evals_budget",
    "smoke_baseline_run_id",
    "smoke_scenarios",
    "smoke_specs",
    "suite_specs",
    "time_budget",
]
