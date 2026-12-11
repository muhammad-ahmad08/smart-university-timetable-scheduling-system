"""Spec 7 result schema, append/resume and manifest tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from timetabler.experiments.datasets import problem
from timetabler.experiments.integrity import preflight
from timetabler.experiments.manifest import (
    build_manifest,
    calibration_warning,
    dependency_versions,
    git_info,
    solver_code_hash,
    write_manifest,
)
from timetabler.experiments.results import (
    FAILURE_COLUMNS,
    REPAIR_COLUMNS,
    RESULT_COLUMNS,
    append_failure,
    append_result,
    load_failures,
    load_results,
    row_from_result,
    write_results,
)
from timetabler.experiments.suites import e1_specs
from timetabler.solvers import solve


def test_result_schema_is_fixed_and_row_math_is_consistent(tiny_problem) -> None:
    spec = next(spec for spec in e1_specs() if spec.algorithm == "ga" and spec.seed == 0 and spec.budget.mode == "evals")
    result = solve(
        tiny_problem,
        {
            "population": 4,
            "max_evaluations": 8,
            "time_budget_s": None,
            "stagnation_generations": 100000,
        },
        seed=0,
    )
    row = row_from_result(spec, result, solver_code_hash="abc")
    assert tuple(row) == RESULT_COLUMNS
    assert row["run_id"] == spec.run_id
    assert row["soft_total"] + tiny_problem.config.hard_weight * row["hard_violations"] == pytest.approx(
        row["total_cost"]
    )
    assert row["student_score"] == pytest.approx(
        row["s1"] + row["s2"] + row["s5"] + row["s7"]
    )
    assert row["teacher_score"] == pytest.approx(row["s3"] + row["s6"])
    assert row["s11"] >= 0.0 and row["w11"] >= 0.0
    assert row["params_json"].startswith("{")
    assert row["time_to_5pct_s"] is None


def test_append_load_truncated_line_and_atomic_rewrite(tmp_path: Path, tiny_problem) -> None:
    path = tmp_path / "results.csv"
    spec = e1_specs()[0]
    result = solve(tiny_problem, {"population": 4, "max_evaluations": 8}, seed=0)
    row = row_from_result(spec, result, solver_code_hash="abc")
    append_result(path, row)
    append_result(path, {**row, "run_id": "second"})
    assert list(load_results(path)["run_id"]) == [row["run_id"], "second"]

    with path.open("a", encoding="utf-8") as handle:
        handle.write("truncated,row,without,enough,fields\n")
    frame = load_results(path)
    assert list(frame["run_id"]) == [row["run_id"], "second"]

    frame.loc[frame["run_id"] == row["run_id"], "verified"] = True
    write_results(path, frame)
    reloaded = load_results(path)
    assert list(reloaded.columns) == list(RESULT_COLUMNS)
    assert bool(reloaded.loc[reloaded["run_id"] == row["run_id"], "verified"].iloc[0]) is True


def test_failure_csv_schema(tmp_path: Path) -> None:
    path = tmp_path / "failures.csv"
    append_failure(
        path,
        {
            "run_id": "exp-x",
            "task": "solve",
            "exception": "boom",
            "traceback": "trace",
            "timestamp": "now",
        },
    )
    frame = load_failures(path)
    assert list(frame.columns) == list(FAILURE_COLUMNS)
    assert frame.iloc[0]["exception"] == "boom"
    assert len(REPAIR_COLUMNS) == 23


def test_manifest_hash_is_deterministic_and_fields_exist() -> None:
    first = solver_code_hash()
    second = solver_code_hash()
    assert first == second
    assert len(first) == 64
    assert git_info().keys() == {"git_commit", "git_dirty"}
    assert dependency_versions()["python"]
    manifest = build_manifest(
        workers=2,
        budgets={"T": 60, "N": 30000},
        seeds=[0, 1],
        suite="smoke",
        dataset_ids=["scaled_50"],
        run_counts={"e1": 40},
    )
    for key in (
        "git_commit",
        "git_dirty",
        "solver_code_hash",
        "dependencies",
        "machine",
        "datasets",
        "config",
        "run_counts",
        "history",
    ):
        assert key in manifest
    assert manifest["datasets"]["scaled_50"]["events"] > 0
    assert manifest["config"]["weights"]["S1"] == 10.0
    json.dumps(manifest)


def test_partial_manifest_write_merges_datasets_budgets_suites_and_history(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_manifest(
        path,
        {
            "created_at": "pass-start",
            "suite": "all",
            "suites": ["all"],
            "git_commit": "pass-commit",
            "solver_code_hash": "same-hash",
            "run_counts": {"e1": 40, "total": 282},
            "budgets": {"T": 60, "N": 30000},
            "datasets": {"base": {"fingerprint": "fp-base"}},
            "history": [],
        },
    )
    write_manifest(
        path,
        {
            "created_at": "retry",
            "suite": "e9",
            "suites": ["e9"],
            "git_commit": "fix-commit",
            "solver_code_hash": "same-hash",
            "run_counts": {"e9": 20, "total": 20},
            "budgets": {"resolve_evals": 20000},
            "datasets": {"scaled_50": {"fingerprint": "fp-50"}},
            "history": [],
        },
    )

    merged = json.loads(path.read_text(encoding="utf-8"))
    assert merged["suite"] == "all"
    assert merged["suites"] == ["all", "e9"]
    assert merged["datasets"] == {
        "base": {"fingerprint": "fp-base"},
        "scaled_50": {"fingerprint": "fp-50"},
    }
    assert merged["budgets"] == {"N": 30000, "T": 60, "resolve_evals": 20000}
    assert merged["run_counts"]["total"] == 282
    assert {entry["git_commit"] for entry in merged["history"]} == {
        "pass-commit",
        "fix-commit",
    }


def test_preflight_reports_config_and_repair_scale() -> None:
    payload = preflight("unused", suite="e1", calibrate=False, save=False)

    assert payload["config"]["friday_break_is_hard"] is False
    assert payload["config"]["reserved_blocks"] == []
    assert payload["hard_weight"] == 1000.0
    assert payload["lambda_perturbation"] == 20.0
    assert "repair_penalty_scale" not in payload

    scale = payload["repair_delta_scale"]
    assert scale["room_only"] == 1
    assert scale["same_day_slot"] == 2
    assert scale["day_change"] == 3
    base = problem("base")
    shared = next(event for event in base.events if len(event.section_ids) > 1)
    assert scale["extra_section"] == len(shared.section_ids) - 1


def test_derived_threshold_columns_use_comparable_histories(tmp_path: Path) -> None:
    import csv as csv_module

    import pandas as pd

    from timetabler.experiments.analysis.pipeline import _update_derived

    common = {
        "dataset_id": "base",
        "budget_mode": "evals",
        "weights_profile": "balanced",
        "weight_multipliers": "{}",
        "feasible": True,
    }
    rows = [
        {**common, "run_id": "e1-ga", "experiment": "e1", "config_key": "default-evals-base", "algorithm": "ga", "soft_total": 10.0},
        {**common, "run_id": "e1-sa", "experiment": "e1", "config_key": "default-evals-base", "algorithm": "sa", "soft_total": 12.0},
        {**common, "run_id": "e5-sa", "experiment": "e5", "config_key": "alpha0.99-evals-base", "algorithm": "sa", "soft_total": 1.0},
    ]
    histories = {
        "e1-ga": [
            {"evaluations": 0, "elapsed_s": 0, "best_hv": 1, "best_soft": 20},
            {"evaluations": 10, "elapsed_s": 1, "best_hv": 0, "best_soft": 10},
        ],
        "e1-sa": [
            {"evaluations": 0, "elapsed_s": 0, "best_hv": 1, "best_soft": 30},
            {"evaluations": 10, "elapsed_s": 1, "best_hv": 0, "best_soft": 15},
            {"evaluations": 20, "elapsed_s": 2, "best_hv": 0, "best_soft": 12},
            {"evaluations": 30, "elapsed_s": 3, "best_hv": 0, "best_soft": 10.4},
            {"evaluations": 40, "elapsed_s": 4, "best_hv": 0, "best_soft": 10},
        ],
        "e5-sa": [
            {"evaluations": 0, "elapsed_s": 0, "best_hv": 1, "best_soft": 20},
            {"evaluations": 10, "elapsed_s": 1, "best_hv": 0, "best_soft": 1},
        ],
    }
    runs = tmp_path / "runs"
    runs.mkdir()
    for run_id, history in histories.items():
        with (runs / f"{run_id}.history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv_module.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    updated = _update_derived(tmp_path, pd.DataFrame(rows)).set_index("run_id")
    assert updated.loc["e1-sa", "time_to_5pct_s"] == 3.0
    assert updated.loc["e1-sa", "time_to_10pct_s"] == 3.0
    assert updated.loc["e1-sa", "time_to_25pct_s"] == 2.0
    assert updated.loc["e1-sa", "time_to_50pct_s"] == 1.0
    assert updated.loc["e1-sa", "time_to_ga_median_s"] == 4.0
    assert updated.loc["e1-sa", "evals_to_ga_median"] == 40
    assert updated.loc["e5-sa", "time_to_5pct_s"] == 1.0


def test_t2_excludes_e3_and_serial_timing_is_reported_separately() -> None:
    import pandas as pd

    from timetabler.experiments.analysis.tables import table_e3_timing, table_t2

    results = _synthetic_results(count=10)
    e1 = results[(results["experiment"] == "e1") & (results["budget_mode"] == "time")]
    e3_rows = []
    for row in e1[e1["seed"].isin([0, 1, 2])].to_dict("records"):
        row = dict(row)
        row.update(
            {
                "run_id": f"e3-{row['algorithm']}-{row['seed']}",
                "experiment": "e3",
                "config_key": "timing-serial-time60-base",
                "runtime_s": 60.0,
                "evaluations": 6000 if row["algorithm"] == "ga" else 12000,
                "evals_per_s": 100.0 if row["algorithm"] == "ga" else 200.0,
            }
        )
        e3_rows.append(row)
    results = pd.concat([results, pd.DataFrame(e3_rows)], ignore_index=True)

    t2 = table_t2(results)
    assert len(t2) == 4
    assert set(t2["n"]) == {10}
    e3 = table_e3_timing(results).set_index("algorithm")
    assert e3.loc["ga", "n"] == 3
    assert e3.loc["ga", "serial_evals_per_s"] == 100.0
    assert e3.loc["sa", "serial_evals_per_s"] == 200.0
    assert e3.loc["ga", "serial_to_parallel_ratio"] == pytest.approx(0.1)


def test_calibration_warning_threshold() -> None:
    assert calibration_warning(0.79) is not None
    assert calibration_warning(0.8) is None
    assert calibration_warning(1.2) is None


def _synthetic_results(count: int = 3) -> "pd.DataFrame":
    import json as _json

    import pandas as pd

    rows = []
    def base(run_id, experiment, algorithm, mode, dataset, scale, seed, **extra):
        row = {column: 0.0 for column in RESULT_COLUMNS}
        row.update(
            {
                "run_id": run_id,
                "experiment": experiment,
                "config_key": f"{experiment}-{algorithm}-{mode}",
                "factor": "",
                "level": "",
                "algorithm": algorithm,
                "dataset_id": dataset,
                "scale": scale,
                "seed": seed,
                "budget_mode": mode,
                "time_budget_s": 60.0 if mode == "time" else 300.0,
                "max_evaluations": None if mode == "time" else 30000,
                "weights_profile": "balanced",
                "weight_multipliers": _json.dumps({}),
                "hard_violations": 0,
                "soft_total": 10.0 + seed,
                "total_cost": 10.0 + seed,
                "feasible": True,
                "runtime_s": 1.0 + seed * 0.1,
                "evaluations": 1000 + seed,
                "full_evaluations": 1000,
                "delta_evaluations": 0,
                "evals_per_s": 1000.0,
                "stop_reason": "max_evaluations",
                "deterministic": True,
                "time_to_first_feasible_s": 0.5,
                "evals_to_first_feasible": 10,
                "time_to_5pct_s": 1.0,
                "evals_to_5pct": 20,
                "time_to_10pct_s": None,
                "evals_to_10pct": None,
                "time_to_25pct_s": None,
                "evals_to_25pct": None,
                "time_to_50pct_s": None,
                "evals_to_50pct": None,
                "time_to_ga_median_s": None,
                "evals_to_ga_median": None,
                "iterations_or_generations": 50,
                "final_temperature": 1.0,
                "reheats": 0,
                "student_score": 2.0 + seed * 0.1,
                "teacher_score": 3.0 + seed * 0.1,
                "verified": True,
                "stress": False,
                "solver_code_hash": "abc",
                "params_json": "{}",
            }
        )
        for index in range(1, 12):
            row[f"s{index}"] = 0.1
            row[f"w{index}"] = 0.5
        row.update(extra)
        return row

    for seed in range(count):
        for algorithm in ("ga", "sa"):
            for mode in ("time", "evals"):
                rows.append(base(f"e1-{algorithm}-{mode}-{seed}", "e1", algorithm, mode, "base", 1.0, seed))
    for dataset, scale in (("scaled_50", 0.5), ("scaled_150", 1.5)):
        for algorithm in ("ga", "sa"):
            for seed in range(count):
                rows.append(base(f"e4-{dataset}-{algorithm}-{seed}", "e4", algorithm, "evals", dataset, scale, seed))
    for algorithm in ("ga", "sa"):
        for level, offset in (("default", 0.0), ("100", 1.0)):
            for seed in range(count):
                rows.append(
                    base(
                        f"e5-{algorithm}-{level}-{seed}", "e5", algorithm, "time", "base", 1.0, seed,
                        factor="default" if level == "default" else "population",
                        level=level,
                        total_cost=10.0 + offset + seed,
                    )
                )
    for seed in range(count):
        rows.append(base(f"e7-{seed}", "e7", "sa", "time", "base", 1.0, seed, stress=True, hard_violations=1, feasible=False, h2=1))
    for config, offset in (("w_s1x1_s3x1", 0.0), ("w_s1x4_s3x1", 1.0)):
        for seed in range(count):
            rows.append(
                base(
                    f"e8-{config}-{seed}", "e8", "sa", "time", "base", 1.0, seed,
                    config_key=f"{config}-time30-base",
                    weight_multipliers=_json.dumps({"S1": 4.0}),
                    student_score=2.0 + offset,
                    teacher_score=3.0,
                )
            )
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def _synthetic_repair() -> "pd.DataFrame":
    import pandas as pd

    rows = []
    for strategy in ("repair", "full_resolve_warm", "full_resolve_cold"):
        for scenario in range(2):
            rows.append(
                {
                    "scenario": scenario,
                    "scenario_seed": scenario,
                    "kind": "teacher_unavailable",
                    "scope": "day",
                    "entity_id": "T-1",
                    "n_slots": 2,
                    "strategy": strategy,
                    "status": "repaired",
                    "level_reached": 1,
                    "affected_events": "[]",
                    "moved_count": 2 + scenario,
                    "neighbourhood_size": 5,
                    "moved_fraction": 0.4,
                    "perturbation": 1.0,
                    "soft_before": 10.0,
                    "soft_after": 10.5,
                    "delta_soft": 0.5,
                    "repair_cost": 11.0,
                    "feasible": True,
                    "runtime_s": 0.4,
                    "evaluations": 100,
                    "deterministic": True,
                    "run_id": f"e9-{strategy}-{scenario}",
                }
            )
    return pd.DataFrame(rows, columns=list(REPAIR_COLUMNS))


def test_tables_and_figures_build_and_write(tmp_path: Path) -> None:
    import json as _json

    import pandas as pd
    from PIL import Image

    from timetabler.experiments.analysis.figures import build_all_figures, write_figure
    from timetabler.experiments.analysis.summary import build_analysis_report, build_numbers, write_summary
    from timetabler.experiments.analysis.tables import build_all_tables, write_table

    results = _synthetic_results()
    repair = _synthetic_repair()
    fairness = pd.DataFrame(
        [
            {"algorithm": "ga", "group_kind": "rank", "group": "Lecturer", "n": 10, "mean_penalty": 1.0, "gini": 0.1, "max_mean_ratio": 1.2},
            {"algorithm": "sa", "group_kind": "rank", "group": "Lecturer", "n": 10, "mean_penalty": 0.8, "gini": 0.2, "max_mean_ratio": 1.3},
        ]
    )
    manifest_payload = {
        "git_commit": "abc123",
        "solver_code_hash": "hash",
        "suite": "all",
        "workers": 2,
        "dependencies": {"numpy": "1"},
        "machine": {"cpu_count": 4},
        "datasets": {
            "base": {"events": 255},
            "scaled_50": {"events": 129},
            "scaled_150": {"events": 384},
        },
        "calibration": {"ratio": 1.0},
    }
    teacher_tests = {
        "rank": {
            "group_a": "junior", "group_b": "senior", "n_a": 24, "n_b": 12,
            "U": 100.0, "p": 0.01, "cliffs_delta": 0.4, "magnitude": "medium",
        },
        "employment": {
            "group_a": "full_time", "group_b": "part_time", "n_a": 30, "n_b": 6,
            "U": 50.0, "p": 0.02, "cliffs_delta": 0.3, "magnitude": "small",
        },
    }
    tables = build_all_tables(
        results, repair, manifest_payload, fairness=fairness, teacher_tests=teacher_tests
    )
    assert set(tables) == {f"T{i}" for i in range(13)}
    assert "time_to_50pct_censored" in tables["T2"].columns
    assert "evals_to_ga_median_median" in tables["T2"].columns
    assert "p_method" in tables["T5"].columns
    assert set(tables["T5"]["p_method"]) == {"asymptotic"}
    assert set(tables["T3"]["dataset_id"]) == {"base", "scaled_50", "scaled_150"}
    assert len(tables["T3"]) == 6
    assert tables["T3"]["growth_exponent"].notna().all()
    assert len(tables["T12"]) == 2
    for name, frame in tables.items():
        write_table(frame, name, tmp_path / "tables", caption_text=f"{name} caption")
    for name in (f"T{i}" for i in range(13)):
        for suffix in (".csv", ".md", ".tex"):
            assert (tmp_path / "tables" / f"{name}{suffix}").is_file()
    captions = (tmp_path / "captions.md").read_text(encoding="utf-8")
    assert "T0 caption" in captions and "T9 caption" in captions

    histories = {
        "ga": [[{"evaluations": 0, "elapsed_s": 0.0, "best_soft": 12.0}, {"evaluations": 10, "elapsed_s": 1.0, "best_soft": 10.0}]],
        "sa": [[{"evaluations": 0, "elapsed_s": 0.0, "best_soft": 11.0}, {"evaluations": 10, "elapsed_s": 1.0, "best_soft": 9.0}]],
    }
    figures = build_all_figures(results, repair, histories=histories, fairness=fairness, manifest_payload=manifest_payload)
    assert set(figures) == {f"F{i}" for i in range(1, 10)}
    assert len(figures["F3"].axes[0].collections) == 2
    assert all(len(collection.get_offsets()) == 3 for collection in figures["F3"].axes[0].collections)
    for name, figure in figures.items():
        write_figure(figure, name, tmp_path / "figures", caption_text=f"{name} caption")
    for name in (f"F{i}" for i in range(1, 10)):
        png = tmp_path / "figures" / f"{name}.png"
        assert png.is_file() and png.stat().st_size > 0
        with Image.open(png) as image:
            assert round(float(image.info.get("dpi", (0, 0))[0])) == 300
        assert _json.loads((tmp_path / "figures" / f"{name}.json").read_text(encoding="utf-8"))

    numbers = build_numbers(results, repair, manifest_payload=manifest_payload)
    assert numbers["headline"]
    assert numbers["headline"]["e6.evals.mann_whitney"]["value"]["method"] == "asymptotic"
    assert numbers["headline"]["e4.base.ga.runtime_mean"]["n"] == 3
    assert numbers["headline"]["e4.ga.growth_exponent"]["n"] == 3
    assert all({"value", "source", "n"} <= set(entry) for entry in numbers["headline"].values())
    report = build_analysis_report(results, repair, manifest_payload=manifest_payload, censored=["x"])
    assert "significant" not in report
    write_summary(tmp_path, numbers, report)
    assert (tmp_path / "numbers.json").is_file()
    assert (tmp_path / "analysis_report.md").is_file()


def test_empty_figures_and_tables_do_not_raise(tmp_path: Path) -> None:
    import pandas as pd

    from timetabler.experiments.analysis.figures import build_all_figures, write_figure
    from timetabler.experiments.analysis.tables import build_all_tables

    empty = pd.DataFrame(columns=list(RESULT_COLUMNS))
    tables = build_all_tables(empty, pd.DataFrame(columns=list(REPAIR_COLUMNS)), None)
    assert len(tables) == 13
    figures = build_all_figures(empty, pd.DataFrame(columns=list(REPAIR_COLUMNS)))
    for name, figure in figures.items():
        write_figure(figure, name, tmp_path / "figures", caption_text=name)


def test_impossible_repair_rows_are_excluded_from_move_statistics_and_reported() -> None:
    import pandas as pd

    from timetabler.experiments.analysis.figures import figure_f8
    from timetabler.experiments.analysis.summary import build_analysis_report, build_numbers
    from timetabler.experiments.analysis.tables import table_t8

    repair = _synthetic_repair()
    for strategy in ("repair", "full_resolve_warm", "full_resolve_cold"):
        row = {column: "" for column in REPAIR_COLUMNS}
        row.update(
            {
                "scenario": 2,
                "scenario_seed": 2,
                "kind": "teacher_unavailable",
                "scope": "week",
                "entity_id": "T-035",
                "n_slots": 30,
                "strategy": strategy,
                "status": "impossible",
                "level_reached": 0,
                "affected_events": "[]",
                "moved_count": float("nan"),
                "neighbourhood_size": 6,
                "moved_fraction": float("nan"),
                "perturbation": float("nan"),
                "soft_before": 10.0,
                "soft_after": float("nan"),
                "delta_soft": float("nan"),
                "repair_cost": float("nan"),
                "feasible": False,
                "runtime_s": 0.01,
                "evaluations": 0,
                "deterministic": True,
                "run_id": f"e9-{strategy}-2",
                "impossible_reason": "E_TEACHER_OVERLOAD: no weekly availability",
            }
        )
        repair = pd.concat([repair, pd.DataFrame([row])], ignore_index=True)

    t8 = table_t8(repair).set_index("strategy")
    for strategy in ("repair", "full_resolve_warm", "full_resolve_cold"):
        assert t8.loc[strategy, "n"] == 3
        assert t8.loc[strategy, "n_solvable"] == 2
        assert t8.loc[strategy, "n_impossible_scenarios"] == 1
        assert t8.loc[strategy, "success_rate"] == pytest.approx(2 / 3)
        assert t8.loc[strategy, "successes_all"] == "2/3"
        assert t8.loc[strategy, "successes_solvable"] == "2/2"
        assert t8.loc[strategy, "moves_median"] == pytest.approx(2.5)
        assert "E_TEACHER_OVERLOAD" in t8.loc[strategy, "impossible_reasons"]
        assert '"repaired": 2' in t8.loc[strategy, "status_distribution"]
        assert '"impossible": 1' in t8.loc[strategy, "status_distribution"]

    figure = figure_f8(repair)
    assert "Impossible scenarios: 1" in figure._suptitle.get_text()
    assert "E_TEACHER_OVERLOAD" in figure._suptitle.get_text()

    numbers = build_numbers(pd.DataFrame(), repair)
    assert numbers["headline"]["e9.impossible_scenarios"]["value"] == 1
    assert "E_TEACHER_OVERLOAD" in numbers["headline"]["e9.impossible_reasons"]["value"][0]
    assert numbers["headline"]["e9.repair.success_count_all"]["value"] == "2/3"
    assert numbers["headline"]["e9.repair.success_count_solvable"]["value"] == "2/2"
    report = build_analysis_report(pd.DataFrame(), repair)
    assert "impossible scenarios=1" in report
    assert "E_TEACHER_OVERLOAD" in report


def test_no_hex_colour_literals_in_figures_or_tables() -> None:
    import re

    root = Path(__file__).resolve().parents[1] / "timetabler" / "experiments" / "analysis"
    pattern = re.compile(r"#[0-9a-fA-F]{6}")
    for name in ("figures.py", "tables.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert not pattern.search(text), name


def test_analysis_pipeline_writes_tables_figures_and_summary(tmp_path: Path) -> None:
    from timetabler.experiments.analysis.pipeline import analyze_results
    from timetabler.experiments.results import write_results

    results = _synthetic_results()
    write_results(tmp_path / "results.csv", results)
    _synthetic_repair().to_csv(tmp_path / "repair_results.csv", index=False)
    (tmp_path / "manifest.json").write_text(
        '{"git_commit": "abc", "solver_code_hash": "h", "suite": "e1"}',
        encoding="utf-8",
    )
    outcome = analyze_results(tmp_path, skip_verify=True)
    assert len(outcome["tables"]) == 14
    assert (tmp_path / "tables" / "E3_timing.csv").is_file()
    assert (tmp_path / "tables" / "T10.csv").is_file()
    assert (tmp_path / "tables" / "T11.csv").is_file()
    assert (tmp_path / "tables" / "T12.csv").is_file()
    assert len(outcome["figures"]) == 9
    for index in range(10):
        assert (tmp_path / "tables" / f"T{index}.csv").is_file()
    for index in range(1, 10):
        assert (tmp_path / "figures" / f"F{index}.png").is_file()
    assert (tmp_path / "numbers.json").is_file()
    assert (tmp_path / "analysis_report.md").is_file()
    assert (tmp_path / "captions.md").is_file()
    assert outcome["numbers"]["headline"]
