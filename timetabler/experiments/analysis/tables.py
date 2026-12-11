"""Build report tables T0-T9 from results data only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from timetabler.experiments.analysis.curves import pareto_front
from timetabler.experiments.analysis.stats import (
    bootstrap_ci,
    holm,
    mann_whitney,
    summarize,
)
from timetabler.experiments.style import caption

SOFT_TERMS = tuple(f"S{i}" for i in range(1, 12))


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)


def _escape_latex(value: Any) -> str:
    text = str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        text = text.replace(old, new)
    return text


def _markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in frame.columns) + " |")
    return "\n".join(lines) + "\n"


def _latex(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    columns = [str(column) for column in frame.columns]
    lines = [r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline"]
    lines.append(" & ".join(_escape_latex(column) for column in columns) + r" \\")
    lines.append(r"\hline")
    for _, row in frame.iterrows():
        lines.append(" & ".join(_escape_latex(row[column]) for column in frame.columns) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def write_table(
    frame: pd.DataFrame,
    name: str,
    out_dir: Path,
    *,
    caption_text: str,
) -> None:
    """Write one table as CSV, Markdown and LaTeX and append its caption."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.md").write_text(_markdown(frame), encoding="utf-8")
    (out_dir / f"{name}.tex").write_text(_latex(frame), encoding="utf-8")
    captions = out_dir.parent / "captions.md"
    with captions.open("a", encoding="utf-8") as handle:
        handle.write(f"**{name}**: {caption_text}\n\n")


def table_t0(manifest_payload: dict[str, Any] | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if manifest_payload:
        rows.extend(
            [
                {"item": "git commit", "value": manifest_payload.get("git_commit")},
                {"item": "git dirty", "value": manifest_payload.get("git_dirty")},
                {"item": "solver code hash", "value": manifest_payload.get("solver_code_hash")},
                {"item": "suite", "value": manifest_payload.get("suite")},
                {"item": "workers", "value": manifest_payload.get("workers")},
            ]
        )
        for name, value in (manifest_payload.get("dependencies") or {}).items():
            rows.append({"item": f"version: {name}", "value": value})
        for name, value in (manifest_payload.get("machine") or {}).items():
            rows.append({"item": f"machine: {name}", "value": value})
        for dataset_id, info in (manifest_payload.get("datasets") or {}).items():
            rows.append({"item": f"dataset: {dataset_id}", "value": json.dumps(info, sort_keys=True)})
        rows.append({"item": "calibration", "value": json.dumps(manifest_payload.get("calibration"), sort_keys=True)})
    return pd.DataFrame(rows, columns=["item", "value"])


def table_t1(results: pd.DataFrame, manifest_payload: dict[str, Any] | None = None) -> pd.DataFrame:
    columns = [
        "algorithm", "budget_mode", "n", "feasibility_rate", "hv_mean", "hv_max",
        "soft_mean", "soft_sd", "soft_median", "soft_min", "soft_max", "n_feasible",
        "runtime_mean", "evaluations_mean", "evals_per_s",
        *[f"{term}_mean" for term in SOFT_TERMS],
        *[f"w_{term}_mean" for term in SOFT_TERMS],
    ]
    if results.empty:
        return _empty(columns)
    e1 = results[results["experiment"] == "e1"]
    if e1.empty:
        return _empty(columns)
    rows = []
    for (algorithm, mode), group in e1.groupby(["algorithm", "budget_mode"], sort=True):
        feasible = group[group["feasible"]]
        soft = feasible["soft_total"].astype(float) if not feasible.empty else pd.Series(dtype=float)
        stats = summarize(soft.tolist())
        row = {
            "algorithm": algorithm,
            "budget_mode": mode,
            "n": len(group),
            "feasibility_rate": float(group["feasible"].mean()),
            "hv_mean": float(group["hard_violations"].mean()),
            "hv_max": int(group["hard_violations"].max()),
            "soft_mean": stats["mean"],
            "soft_sd": stats["sd"],
            "soft_median": stats["median"],
            "soft_min": stats["min"],
            "soft_max": stats["max"],
            "n_feasible": int(len(feasible)),
            "runtime_mean": float(group["runtime_s"].mean()),
            "evaluations_mean": float(group["evaluations"].mean()),
            "evals_per_s": float(group["evals_per_s"].mean()),
        }
        for term in SOFT_TERMS:
            row[f"{term}_mean"] = float(group[f"s{term[1:]}"].mean())
        for term in SOFT_TERMS:
            row[f"w_{term}_mean"] = float(group[f"w{term[1:]}"].mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def _iqr(values: pd.Series) -> tuple[float, float, float]:
    clean = values.dropna().astype(float)
    if clean.empty:
        nan = float("nan")
        return (nan, nan, nan)
    return (float(clean.median()), float(clean.quantile(0.25)), float(clean.quantile(0.75)))


def table_t2(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "algorithm", "budget_mode", "n", "time_to_first_feasible_median", "time_to_first_feasible_q1",
        "time_to_first_feasible_q3", "first_feasible_censored", "evals_to_first_feasible_median",
        "time_to_5pct_median", "time_to_5pct_q1", "time_to_5pct_q3", "time_to_5pct_censored",
        "evals_to_5pct_median", "evals_to_5pct_censored",
        "time_to_10pct_median", "time_to_10pct_q1", "time_to_10pct_q3",
        "time_to_10pct_censored", "evals_to_10pct_median", "evals_to_10pct_censored",
        "time_to_25pct_median", "time_to_25pct_q1", "time_to_25pct_q3",
        "time_to_25pct_censored", "evals_to_25pct_median", "evals_to_25pct_censored",
        "time_to_50pct_median", "time_to_50pct_q1", "time_to_50pct_q3",
        "time_to_50pct_censored", "evals_to_50pct_median", "evals_to_50pct_censored",
        "time_to_ga_median_s_median", "time_to_ga_median_s_q1", "time_to_ga_median_s_q3",
        "time_to_ga_median_s_censored", "evals_to_ga_median_median", "evals_to_ga_median_censored",
        "final_cost_median",
    ]
    if results.empty:
        return _empty(columns)
    selected = results[results["experiment"] == "e1"]
    if selected.empty:
        return _empty(columns)
    rows = []
    for (algorithm, mode), group in selected.groupby(["algorithm", "budget_mode"], sort=True):
        time_first = _iqr(group["time_to_first_feasible_s"])
        row: dict[str, Any] = {
            "algorithm": algorithm,
            "budget_mode": mode,
            "n": len(group),
            "time_to_first_feasible_median": time_first[0],
            "time_to_first_feasible_q1": time_first[1],
            "time_to_first_feasible_q3": time_first[2],
            "first_feasible_censored": int(group["time_to_first_feasible_s"].isna().sum()),
            "evals_to_first_feasible_median": float(group["evals_to_first_feasible"].median()),
            "final_cost_median": float(group["total_cost"].median()),
        }
        threshold_specs = (
            ("5pct", "time_to_5pct_s", "evals_to_5pct"),
            ("10pct", "time_to_10pct_s", "evals_to_10pct"),
            ("25pct", "time_to_25pct_s", "evals_to_25pct"),
            ("50pct", "time_to_50pct_s", "evals_to_50pct"),
            ("ga_median", "time_to_ga_median_s", "evals_to_ga_median"),
        )
        for tag, time_column, evals_column in threshold_specs:
            time_stats = _iqr(group[time_column])
            evals = group[evals_column].dropna().astype(float)
            if tag == "5pct":
                time_prefix = "time_to_5pct"
                evals_prefix = "evals_to_5pct"
            elif tag == "ga_median":
                time_prefix = "time_to_ga_median_s"
                evals_prefix = "evals_to_ga_median"
            else:
                time_prefix = f"time_to_{tag}"
                evals_prefix = f"evals_to_{tag}"
            row.update(
                {
                    f"{time_prefix}_median": time_stats[0],
                    f"{time_prefix}_q1": time_stats[1],
                    f"{time_prefix}_q3": time_stats[2],
                    f"{time_prefix}_censored": int(group[time_column].isna().sum()),
                    f"{evals_prefix}_median": float(evals.median()) if not evals.empty else float("nan"),
                    f"{evals_prefix}_censored": int(group[evals_column].isna().sum()),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def table_e3_timing(results: pd.DataFrame) -> pd.DataFrame:
    """Compare stored serial E3 timing runs to matching E1 time-mode runs."""

    columns = [
        "algorithm", "n", "serial_evals_per_s", "parallel_evals_per_s",
        "serial_to_parallel_ratio", "serial_runtime_mean_s", "parallel_runtime_mean_s",
    ]
    if results.empty:
        return _empty(columns)
    serial = results[(results["experiment"] == "e3") & (results["budget_mode"] == "time")]
    parallel = results[(results["experiment"] == "e1") & (results["budget_mode"] == "time")]
    rows: list[dict[str, Any]] = []
    for algorithm in ("ga", "sa"):
        serial_group = serial[serial["algorithm"] == algorithm]
        parallel_group = parallel[parallel["algorithm"] == algorithm]
        common_seeds = set(serial_group["seed"]) & set(parallel_group["seed"])
        serial_group = serial_group[serial_group["seed"].isin(common_seeds)]
        parallel_group = parallel_group[parallel_group["seed"].isin(common_seeds)]
        serial_rates = serial_group["evals_per_s"].dropna().astype(float)
        parallel_rates = parallel_group["evals_per_s"].dropna().astype(float)
        n = min(len(serial_rates), len(parallel_rates), len(common_seeds))
        serial_rate = float(serial_rates.mean()) if n else float("nan")
        parallel_rate = float(parallel_rates.mean()) if n else float("nan")
        rows.append(
            {
                "algorithm": algorithm,
                "n": n,
                "serial_evals_per_s": serial_rate,
                "parallel_evals_per_s": parallel_rate,
                "serial_to_parallel_ratio": serial_rate / parallel_rate if parallel_rate else float("nan"),
                "serial_runtime_mean_s": float(serial_group["runtime_s"].mean()) if n else float("nan"),
                "parallel_runtime_mean_s": float(parallel_group["runtime_s"].mean()) if n else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _growth_exponent(frame: pd.DataFrame) -> float:
    runtime_column = "runtime_s" if "runtime_s" in frame else "runtime_mean"
    data = frame.dropna(subset=["events", runtime_column])
    if len(data) != 3:
        return float("nan")
    x = np.log(data["events"].astype(float).to_numpy())
    y = np.log(data[runtime_column].astype(float).clip(lower=1e-9).to_numpy())
    if np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def table_t3(results: pd.DataFrame, manifest_payload: dict[str, Any] | None = None) -> pd.DataFrame:
    columns = [
        "dataset_id", "scale", "events", "algorithm", "runtime_mean", "runtime_sd",
        "ms_per_evaluation", "final_cost_mean", "feasibility_rate",
        "time_to_first_feasible_median", "growth_exponent",
    ]
    if results.empty:
        return _empty(columns)
    e4 = results[results["experiment"] == "e4"].copy()
    e1_base = results[
        (results["experiment"] == "e1")
        & (results["budget_mode"] == "evals")
        & (pd.to_numeric(results["max_evaluations"], errors="coerce") == 30000)
    ].copy()
    if not e1_base.empty:
        e1_base["dataset_id"] = "base"
        e1_base["scale"] = 1.0
        e4 = pd.concat([e4, e1_base], ignore_index=True)
    if e4.empty:
        return _empty(columns)
    events = {
        key: value.get("events")
        for key, value in ((manifest_payload or {}).get("datasets") or {}).items()
    }
    size_rows: list[dict[str, Any]] = []
    for (dataset_id, algorithm), group in e4.groupby(["dataset_id", "algorithm"], sort=True):
        runtime = summarize(group["runtime_s"].astype(float).tolist())
        per_eval = group["runtime_s"].astype(float) / group["evaluations"].astype(float).clip(lower=1)
        size_rows.append(
            {
                "dataset_id": dataset_id,
                "scale": float(group["scale"].iloc[0]),
                "events": events.get(dataset_id),
                "algorithm": algorithm,
                "runtime_mean": runtime["mean"],
                "runtime_sd": runtime["sd"],
                "ms_per_evaluation": float(per_eval.mean() * 1000.0),
                "final_cost_mean": float(group["total_cost"].mean()),
                "feasibility_rate": float(group["feasible"].mean()),
                "time_to_first_feasible_median": float(group["time_to_first_feasible_s"].median()),
            }
        )
    size_frame = pd.DataFrame(size_rows)
    if size_frame.empty:
        return _empty(columns)
    exponents = {
        algorithm: _growth_exponent(group)
        for algorithm, group in size_frame.groupby("algorithm", sort=True)
    }
    size_frame["growth_exponent"] = size_frame["algorithm"].map(exponents)
    return size_frame.reindex(columns=columns).sort_values(["scale", "algorithm"]).reset_index(drop=True)


def table_t4(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "algorithm", "factor", "level", "n", "feasibility_rate", "final_cost_median",
        "final_cost_min", "final_cost_max", "difference_from_default", "p_raw", "p_holm",
    ]
    if results.empty:
        return _empty(columns)
    e5 = results[results["experiment"] == "e5"]
    if e5.empty:
        return _empty(columns)
    rows = []
    for algorithm, algo_frame in e5.groupby("algorithm", sort=True):
        default = algo_frame[algo_frame["factor"] == "default"]["total_cost"].astype(float).tolist()
        default_median = float(np.median(default)) if default else float("nan")
        factor_pvalues: dict[str, list[float]] = {}
        factor_rows: dict[str, list[dict[str, Any]]] = {}
        for factor, factor_frame in algo_frame.groupby("factor", sort=True):
            factor_rows[factor] = []
            factor_pvalues[factor] = []
            for level, group in factor_frame.groupby("level", sort=True):
                values = group["total_cost"].astype(float).tolist()
                if factor == "default" or level == "default":
                    p_value = 1.0
                else:
                    p_value = mann_whitney(default, values)["p"]
                factor_pvalues[factor].append(p_value)
                factor_rows[factor].append(
                    {
                        "algorithm": algorithm,
                        "factor": factor,
                        "level": level,
                        "n": len(values),
                        "feasibility_rate": float(group["feasible"].mean()),
                        "final_cost_median": float(np.median(values)),
                        "final_cost_min": float(np.min(values)),
                        "final_cost_max": float(np.max(values)),
                        "difference_from_default": float(np.median(values) - default_median),
                        "p_raw": p_value,
                    }
                )
            adjusted = holm(factor_pvalues[factor])
            for row, p_holm in zip(factor_rows[factor], adjusted):
                row["p_holm"] = p_holm
                rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def table_t5(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "budget_mode", "n_ga", "n_sa", "ga_mean", "ga_sd", "ga_median", "sa_mean",
        "sa_sd", "sa_median", "feasibility_ga", "feasibility_sa", "U", "p_raw",
        "p_holm", "cliffs_delta", "magnitude", "bootstrap_low", "bootstrap_high",
        "feasible_soft_ga_median", "feasible_soft_sa_median", "n_feasible_ga", "n_feasible_sa",
        "p_method",
    ]
    if results.empty:
        return _empty(columns)
    e1 = results[results["experiment"] == "e1"]
    if e1.empty:
        return _empty(columns)
    rows = []
    pvalues: list[float] = []
    for mode, group in e1.groupby("budget_mode", sort=True):
        ga = group[group["algorithm"] == "ga"]
        sa = group[group["algorithm"] == "sa"]
        ga_values = ga["total_cost"].astype(float).tolist()
        sa_values = sa["total_cost"].astype(float).tolist()
        test = mann_whitney(ga_values, sa_values)
        ga_stats = summarize(ga_values)
        sa_stats = summarize(sa_values)
        low, high = bootstrap_ci(ga_values, sa_values, n_boot=1000, seed=0)
        pvalues.append(test["p"])
        ga_feasible = ga[ga["feasible"]]["soft_total"].astype(float)
        sa_feasible = sa[sa["feasible"]]["soft_total"].astype(float)
        rows.append(
            {
                "budget_mode": mode,
                "n_ga": len(ga_values),
                "n_sa": len(sa_values),
                "ga_mean": ga_stats["mean"],
                "ga_sd": ga_stats["sd"],
                "ga_median": ga_stats["median"],
                "sa_mean": sa_stats["mean"],
                "sa_sd": sa_stats["sd"],
                "sa_median": sa_stats["median"],
                "feasibility_ga": float(ga["feasible"].mean()),
                "feasibility_sa": float(sa["feasible"].mean()),
                "U": test["U"],
                "p_raw": test["p"],
                "cliffs_delta": test["cliffs_delta"],
                "magnitude": test["magnitude"],
                "p_method": test["method"],
                "bootstrap_low": low,
                "bootstrap_high": high,
                "feasible_soft_ga_median": float(ga_feasible.median()) if not ga_feasible.empty else float("nan"),
                "feasible_soft_sa_median": float(sa_feasible.median()) if not sa_feasible.empty else float("nan"),
                "n_feasible_ga": int(len(ga_feasible)),
                "n_feasible_sa": int(len(sa_feasible)),
            }
        )
    for row, adjusted in zip(rows, holm(pvalues)):
        row["p_holm"] = adjusted
    return pd.DataFrame(rows, columns=columns)


def table_t6(results: pd.DataFrame, diagnosis: pd.DataFrame | None = None) -> pd.DataFrame:
    columns = ["scope", "kind", "count"]
    rows: list[dict[str, Any]] = []
    if not results.empty:
        for scope, frame in (("all", results), ("stress", results[results["stress"] == True])):  # noqa: E712
            for constraint in ("h1", "h2", "h4", "h10"):
                rows.append({"scope": scope, "kind": constraint.upper(), "count": int(frame[constraint].sum())})
    if diagnosis is not None and not diagnosis.empty:
        for category, group in diagnosis.groupby("category", sort=True):
            rows.append({"scope": "diagnosis", "kind": category, "count": len(group)})
    return pd.DataFrame(rows, columns=columns)


def table_t7(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "config_key", "weights", "n", "student_score_mean", "teacher_score_mean",
        "s1_mean", "s6_mean", "feasibility_rate", "pareto",
    ]
    if results.empty:
        return _empty(columns)
    e8 = results[results["experiment"] == "e8"]
    if e8.empty:
        return _empty(columns)
    rows = []
    for config_key, group in e8.groupby("config_key", sort=True):
        rows.append(
            {
                "config_key": config_key,
                "weights": str(group.iloc[0]["weight_multipliers"]),
                "n": len(group),
                "student_score_mean": float(group["student_score"].mean()),
                "teacher_score_mean": float(group["teacher_score"].mean()),
                "s1_mean": float(group["s1"].mean()),
                "s6_mean": float(group["s6"].mean()),
                "feasibility_rate": float(group["feasible"].mean()),
            }
        )
    front = set(
        pareto_front(
            [(row["student_score_mean"], row["teacher_score_mean"]) for row in rows],
            minimize=(True, True),
        )
    )
    for index, row in enumerate(rows):
        row["pareto"] = index in front
    return pd.DataFrame(rows, columns=columns)


def table_t8(repair: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "strategy", "n", "n_solvable", "n_impossible_scenarios", "impossible_reasons",
        "successes_all", "successes_solvable", "status_distribution", "level_distribution",
        "moves_median", "moves_q1", "moves_q3", "moved_fraction_median",
        "perturbation_median", "perturbation_q1", "perturbation_q3",
        "delta_soft_median", "delta_soft_q1", "delta_soft_q3",
        "runtime_median", "runtime_q1", "runtime_q3", "success_rate",
    ]
    if repair.empty:
        return _empty(columns)
    rows = []
    for strategy, group in repair.groupby("strategy", sort=True):
        impossible = group[group["status"] == "impossible"]
        solvable = group[group["status"] != "impossible"]
        moves = _iqr(solvable["moved_count"])
        perturbation = _iqr(solvable["perturbation"])
        delta_soft = _iqr(solvable["delta_soft"])
        runtime = _iqr(solvable["runtime_s"])
        levels = group["level_reached"].value_counts().sort_index()
        statuses = group["status"].value_counts().sort_index()
        reasons = sorted(
            {
                str(reason)
                for reason in impossible.get("impossible_reason", pd.Series(dtype=str)).tolist()
                if str(reason).strip()
            }
        )
        rows.append(
            {
                "strategy": strategy,
                "n": len(group),
                "n_solvable": len(solvable),
                "n_impossible_scenarios": int(impossible["scenario"].nunique()),
                "impossible_reasons": "; ".join(reasons),
                "successes_all": f"{int(group['feasible'].sum())}/{len(group)}",
                "successes_solvable": f"{int(solvable['feasible'].sum())}/{len(solvable)}",
                "status_distribution": json.dumps(
                    {str(key): int(value) for key, value in statuses.items()}
                ),
                "level_distribution": json.dumps({str(key): int(value) for key, value in levels.items()}),
                "moves_median": moves[0],
                "moves_q1": moves[1],
                "moves_q3": moves[2],
                "moved_fraction_median": float(solvable["moved_fraction"].median()),
                "perturbation_median": perturbation[0],
                "perturbation_q1": perturbation[1],
                "perturbation_q3": perturbation[2],
                "delta_soft_median": delta_soft[0],
                "delta_soft_q1": delta_soft[1],
                "delta_soft_q3": delta_soft[2],
                "runtime_median": runtime[0],
                "runtime_q1": runtime[1],
                "runtime_q3": runtime[2],
                "success_rate": float(group["feasible"].mean()),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def table_t9(fairness: pd.DataFrame | None) -> pd.DataFrame:
    columns = ["algorithm", "group_kind", "group", "n", "mean_penalty", "gini", "max_mean_ratio"]
    if fairness is None or fairness.empty:
        return _empty(columns)
    return fairness.reindex(columns=columns)


def table_conflicts_by_room_class(diagnosis: pd.DataFrame | None) -> pd.DataFrame:
    """Count diagnosed event-run conflicts by room type and required capacity."""

    columns = ["room_type", "capacity_class", "n_conflicts", "room_class_utilization"]
    if diagnosis is None or diagnosis.empty:
        return _empty(columns)
    counts = diagnosis.groupby(["room_type", "capacity_class"], sort=True)
    observed = {
        (str(room_type), str(capacity_class)): group
        for (room_type, capacity_class), group in counts
    }
    rows = []
    for room_type in ("lecture", "lab"):
        for capacity_class in ("30", "55"):
            group = observed.get((room_type, capacity_class))
            rows.append(
                {
                    "room_type": room_type,
                    "capacity_class": capacity_class,
                    "n_conflicts": int(len(group)) if group is not None else 0,
                    "room_class_utilization": (
                        float(group["room_class_utilization"].mean())
                        if group is not None and not group.empty else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows, columns=columns)


def table_conflicts_by_day_period(diagnosis: pd.DataFrame | None) -> pd.DataFrame:
    """Count diagnosed conflict events for each weekday/period cell."""

    columns = ["day", "period", "n_conflicts"]
    if diagnosis is None or diagnosis.empty:
        return _empty(columns)
    days = (
        diagnosis[["clash_day_index", "clash_day"]]
        .dropna()
        .drop_duplicates()
        .sort_values("clash_day_index")
    )
    periods = (
        diagnosis[["clash_period_index", "clash_period"]]
        .dropna()
        .drop_duplicates()
        .sort_values("clash_period_index")
    )
    counts = diagnosis.groupby(["clash_day_index", "clash_period_index"]).size()
    rows = []
    for day in days.itertuples(index=False):
        for period in periods.itertuples(index=False):
            rows.append(
                {
                    "day": day.clash_day,
                    "period": period.clash_period,
                    "n_conflicts": int(counts.get((day.clash_day_index, period.clash_period_index), 0)),
                }
            )
    return pd.DataFrame(rows, columns=columns)


def table_teacher_fairness(teacher_tests: dict[str, dict[str, Any]] | None) -> pd.DataFrame:
    """Mann–Whitney tests over one cross-run mean per teacher."""

    columns = [
        "dimension", "group_a", "n_a", "group_b", "n_b", "U", "p",
        "cliffs_delta", "magnitude", "method",
    ]
    rows = []
    for dimension, result in (teacher_tests or {}).items():
        rows.append(
            {
                "dimension": dimension,
                "group_a": result["group_a"],
                "n_a": result["n_a"],
                "group_b": result["group_b"],
                "n_b": result["n_b"],
                "U": result["U"],
                "p": result["p"],
                "cliffs_delta": result["cliffs_delta"],
                "magnitude": result["magnitude"],
                "method": result.get("method", "auto"),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_all_tables(
    results: pd.DataFrame,
    repair: pd.DataFrame,
    manifest_payload: dict[str, Any] | None,
    *,
    fairness: pd.DataFrame | None = None,
    diagnosis: pd.DataFrame | None = None,
    teacher_tests: dict[str, dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    return {
        "T0": table_t0(manifest_payload),
        "T1": table_t1(results, manifest_payload),
        "T2": table_t2(results),
        "T3": table_t3(results, manifest_payload),
        "T4": table_t4(results),
        "T5": table_t5(results),
        "T6": table_t6(results, diagnosis),
        "T7": table_t7(results),
        "T8": table_t8(repair),
        "T9": table_t9(fairness),
        "T10": table_conflicts_by_room_class(diagnosis),
        "T11": table_conflicts_by_day_period(diagnosis),
        "T12": table_teacher_fairness(teacher_tests),
    }


def write_all_tables(
    tables: dict[str, pd.DataFrame],
    out_dir: Path,
    *,
    caption_for: dict[str, str],
) -> None:
    for name, frame in tables.items():
        write_table(frame, name, out_dir, caption_text=caption_for[name])


__all__ = [
    "build_all_tables",
    "table_t0",
    "table_t1",
    "table_t2",
    "table_t3",
    "table_t4",
    "table_t5",
    "table_t6",
    "table_t7",
    "table_t8",
    "table_t9",
    "write_all_tables",
    "write_table",
]
