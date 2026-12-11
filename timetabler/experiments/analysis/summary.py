"""One-page numbers and the auto-generated analysis report draft."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from timetabler.experiments.analysis.stats import holm, mann_whitney, summarize


def teacher_group_tests(teacher_means: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compare one averaged penalty per teacher, avoiding run-level pseudoreplication."""

    comparisons = (
        ("rank", "junior", "senior"),
        ("employment", "full_time", "part_time"),
    )
    output: dict[str, dict[str, Any]] = {}
    if teacher_means is None or teacher_means.empty:
        return output
    for dimension, left_label, right_label in comparisons:
        left = teacher_means.loc[
            teacher_means[dimension] == left_label, "mean_penalty"
        ].astype(float).tolist()
        right = teacher_means.loc[
            teacher_means[dimension] == right_label, "mean_penalty"
        ].astype(float).tolist()
        output[dimension] = {
            "group_a": left_label,
            "group_b": right_label,
            **mann_whitney(left, right),
        }
    return output


def _entry(value: Any, source: str, n: int) -> dict[str, Any]:
    return {"value": value, "source": source, "n": int(n)}


def build_numbers(
    results: pd.DataFrame,
    repair: pd.DataFrame,
    *,
    manifest_payload: dict[str, Any] | None = None,
    diagnosis: pd.DataFrame | None = None,
    teacher_tests: dict[str, dict[str, Any]] | None = None,
    capacity_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Every headline number with its source table and sample size."""

    numbers: dict[str, Any] = {
        "generated_from_commit": (manifest_payload or {}).get("git_commit"),
        "solver_code_hash": (manifest_payload or {}).get("solver_code_hash"),
        "caveats": [
            "SA's advantage is partly cost-model driven: equal wall-clock and equal evaluations are different comparisons.",
            "Results come from one synthetic dataset family and a small number of seeds.",
            "E5 comparisons are exploratory (n = 5 per level).",
            "Rank is never an optimizer input; fairness groups are descriptive only.",
        ],
        "headline": {},
    }
    if not results.empty:
        e1 = results[results["experiment"] == "e1"]
        for (algorithm, mode), group in e1.groupby(["algorithm", "budget_mode"], sort=True):
            prefix = f"e1.{algorithm}.{mode}"
            numbers["headline"][f"{prefix}.n"] = _entry(int(len(group)), "T1", len(group))
            numbers["headline"][f"{prefix}.feasibility_rate"] = _entry(
                float(group["feasible"].mean()), "T1", len(group)
            )
            numbers["headline"][f"{prefix}.total_cost_median"] = _entry(
                float(group["total_cost"].median()), "T1", len(group)
            )
            feasible = group[group["feasible"]]
            numbers["headline"][f"{prefix}.soft_median_feasible"] = _entry(
                float(feasible["soft_total"].median()) if not feasible.empty else None,
                "T1",
                len(feasible),
            )
        e4_sizes = results[results["experiment"] == "e4"].copy()
        base = results[
            (results["experiment"] == "e1")
            & (results["budget_mode"] == "evals")
            & (pd.to_numeric(results["max_evaluations"], errors="coerce") == 30000)
        ].copy()
        if not base.empty:
            base["dataset_id"] = "base"
            e4_sizes = pd.concat([e4_sizes, base], ignore_index=True)
        for scale, group in e4_sizes.groupby("dataset_id", sort=True):
            for algorithm, frame in group.groupby("algorithm", sort=True):
                numbers["headline"][f"e4.{scale}.{algorithm}.runtime_mean"] = _entry(
                    float(frame["runtime_s"].mean()), "T3", len(frame)
                )
        event_counts = {
            dataset_id: int(info["events"])
            for dataset_id, info in ((manifest_payload or {}).get("datasets") or {}).items()
            if info.get("events") is not None
        }
        for algorithm, frame in e4_sizes.groupby("algorithm", sort=True):
            size_means = (
                frame.groupby("dataset_id", sort=True)
                .agg(runtime=("runtime_s", "mean"))
                .reset_index()
            )
            size_means["events"] = size_means["dataset_id"].map(event_counts)
            size_means = size_means.dropna(subset=["events", "runtime"])
            if len(size_means) == 3:
                exponent = float(
                    np.polyfit(
                        np.log(size_means["events"].astype(float)),
                        np.log(size_means["runtime"].astype(float).clip(lower=1e-9)),
                        1,
                    )[0]
                )
            else:
                exponent = None
            numbers["headline"][f"e4.{algorithm}.growth_exponent"] = _entry(
                exponent, "T3", len(size_means)
            )
    if diagnosis is not None and not diagnosis.empty:
        category_counts = {
            str(key): int(value)
            for key, value in diagnosis["category"].value_counts().sort_index().items()
        }
        numbers["headline"]["e7.diagnosis_category_counts"] = _entry(
            category_counts, "T6", len(diagnosis)
        )
    for dimension, result in (teacher_tests or {}).items():
        numbers["headline"][f"e1.teacher_fairness.{dimension}"] = _entry(
            {
                key: result.get(key)
                for key in (
                    "group_a", "group_b", "n_a", "n_b", "U", "p",
                    "cliffs_delta", "magnitude", "method",
                )
            },
            "T12",
            int(result.get("n_a", 0)) + int(result.get("n_b", 0)),
        )
    if not results.empty:
        e6_comparisons: list[tuple[str, dict[str, Any], int]] = []
        for mode, group in e1.groupby("budget_mode", sort=True):
            ga = group[group["algorithm"] == "ga"]["total_cost"].astype(float)
            sa = group[group["algorithm"] == "sa"]["total_cost"].astype(float)
            numbers["headline"][f"e6.{mode}.ga_median"] = _entry(float(ga.median()), "T5", len(ga))
            numbers["headline"][f"e6.{mode}.sa_median"] = _entry(float(sa.median()), "T5", len(sa))
            test = mann_whitney(ga.tolist(), sa.tolist())
            e6_comparisons.append((mode, test, len(ga) + len(sa)))
        for (mode, test, n), p_holm in zip(
            e6_comparisons, holm([test["p"] for _, test, _ in e6_comparisons])
        ):
            numbers["headline"][f"e6.{mode}.mann_whitney"] = _entry(
                {
                    "n_ga": test["n_a"],
                    "n_sa": test["n_b"],
                    "U": test["U"],
                    "p_raw": test["p"],
                    "p_holm": p_holm,
                    "method": test["method"],
                    "cliffs_delta": test["cliffs_delta"],
                    "magnitude": test["magnitude"],
                },
                "T5",
                n,
            )
    base_pressure = (
        (((manifest_payload or {}).get("datasets") or {}).get("base") or {})
        .get("stats", {})
        .get("room_pressure", {})
    )
    for room_type, stats in base_pressure.items():
        capacity = float(stats.get("capacity_cells", 0))
        demanded = float(stats.get("demanded_cells", 0))
        utilization = demanded / capacity if capacity else None
        numbers["headline"][f"base.{room_type}.room_class_utilization"] = _entry(
            utilization, "manifest", 1
        )
    if capacity_summary:
        numbers["headline"]["e9.scenario13.capacity_pools"] = _entry(
            capacity_summary, "E9 stored disrupted dataset", 2
        )
    if not repair.empty:
        impossible = repair[repair["status"] == "impossible"]
        impossible_reasons = sorted(
            {
                str(reason)
                for reason in impossible.get("impossible_reason", pd.Series(dtype=str)).tolist()
                if str(reason).strip()
            }
        )
        numbers["headline"]["e9.impossible_scenarios"] = _entry(
            int(impossible["scenario"].nunique()), "T8", len(repair)
        )
        numbers["headline"]["e9.impossible_reasons"] = _entry(
            impossible_reasons, "T8", len(impossible)
        )
        for strategy, group in repair.groupby("strategy", sort=True):
            solvable = group[group["status"] != "impossible"]
            moved = solvable["moved_count"].dropna().astype(float)
            perturbation = solvable["perturbation"].dropna().astype(float)
            delta_soft = solvable["delta_soft"].dropna().astype(float)
            runtime = solvable["runtime_s"].dropna().astype(float)
            strategy_impossible = group[group["status"] == "impossible"]
            strategy_reasons = sorted(
                {
                    str(reason)
                    for reason in strategy_impossible.get("impossible_reason", pd.Series(dtype=str)).tolist()
                    if str(reason).strip()
                }
            )
            numbers["headline"][f"e9.{strategy}.moves_median"] = _entry(
                float(moved.median()) if not moved.empty else None, "T8", len(moved)
            )
            numbers["headline"][f"e9.{strategy}.moves_iqr"] = _entry(
                [float(moved.quantile(0.25)), float(moved.quantile(0.75))]
                if not moved.empty else None,
                "T8",
                len(moved),
            )
            numbers["headline"][f"e9.{strategy}.perturbation_median"] = _entry(
                float(perturbation.median()) if not perturbation.empty else None,
                "T8",
                len(perturbation),
            )
            numbers["headline"][f"e9.{strategy}.perturbation_iqr"] = _entry(
                [float(perturbation.quantile(0.25)), float(perturbation.quantile(0.75))]
                if not perturbation.empty else None,
                "T8",
                len(perturbation),
            )
            numbers["headline"][f"e9.{strategy}.delta_soft_median"] = _entry(
                float(delta_soft.median()) if not delta_soft.empty else None,
                "T8",
                len(delta_soft),
            )
            numbers["headline"][f"e9.{strategy}.delta_soft_iqr"] = _entry(
                [float(delta_soft.quantile(0.25)), float(delta_soft.quantile(0.75))]
                if not delta_soft.empty else None,
                "T8",
                len(delta_soft),
            )
            numbers["headline"][f"e9.{strategy}.success_rate"] = _entry(
                float(group["feasible"].mean()), "T8", len(group)
            )
            numbers["headline"][f"e9.{strategy}.success_count_all"] = _entry(
                f"{int(group['feasible'].sum())}/{len(group)}", "T8", len(group)
            )
            numbers["headline"][f"e9.{strategy}.success_count_solvable"] = _entry(
                f"{int(solvable['feasible'].sum())}/{len(solvable)}", "T8", len(solvable)
            )
            numbers["headline"][f"e9.{strategy}.impossible_scenarios"] = _entry(
                int(strategy_impossible["scenario"].nunique()), "T8", len(group)
            )
            numbers["headline"][f"e9.{strategy}.impossible_reasons"] = _entry(
                strategy_reasons, "T8", len(strategy_impossible)
            )
            numbers["headline"][f"e9.{strategy}.runtime_median"] = _entry(
                float(runtime.median()) if not runtime.empty else None, "T8", len(runtime)
            )
            numbers["headline"][f"e9.{strategy}.runtime_iqr"] = _entry(
                [float(runtime.quantile(0.25)), float(runtime.quantile(0.75))]
                if not runtime.empty else None,
                "T8",
                len(runtime),
            )
    return numbers


def _numbers_markdown(numbers: dict[str, Any]) -> str:
    lines = ["# Headline numbers", ""]
    for name, entry in sorted(numbers.get("headline", {}).items()):
        lines.append(f"- `{name}` = {entry['value']} (source {entry['source']}, n={entry['n']})")
    lines.append("")
    lines.append("## Caveats")
    for caveat in numbers.get("caveats", []):
        lines.append(f"- {caveat}")
    return "\n".join(lines) + "\n"


def build_analysis_report(
    results: pd.DataFrame,
    repair: pd.DataFrame,
    *,
    manifest_payload: dict[str, Any] | None = None,
    censored: list[str] | None = None,
    excluded: list[str] | None = None,
    mixed_hashes: bool = False,
    missing_experiments: list[str] | None = None,
    diagnosis: pd.DataFrame | None = None,
    teacher_tests: dict[str, dict[str, Any]] | None = None,
    capacity_summary: dict[str, Any] | None = None,
) -> str:
    """Draft cautious findings; this is an aid, not a conclusions section."""

    lines = ["# Experiment analysis draft", ""]
    if manifest_payload:
        lines.extend(
            [
                f"- Commit: `{manifest_payload.get('git_commit')}`",
                f"- Solver code hash: `{manifest_payload.get('solver_code_hash')}`",
                f"- Suite: `{manifest_payload.get('suite')}`",
                "",
            ]
        )
    if mixed_hashes:
        lines.append("**Warning:** mixed solver-code hashes were found in the result files.")
        lines.append("")
    if missing_experiments:
        lines.append("Missing experiments: " + ", ".join(sorted(missing_experiments)))
        lines.append("")
    if not results.empty:
        e1 = results[results["experiment"] == "e1"]
        for (algorithm, mode), group in e1.groupby(["algorithm", "budget_mode"], sort=True):
            feasible = group[group["feasible"]]
            soft = summarize(feasible["soft_total"].astype(float).tolist())
            lines.append(
                f"- E1 {algorithm.upper()} ({mode}): feasibility {group['feasible'].mean():.2f} "
                f"(n={len(group)}), feasible soft median {soft['median']:.3f} "
                f"(n={soft['n']})."
            )
        if not e1.empty:
            milestones = (
                ("5%", "time_to_5pct_s"),
                ("10%", "time_to_10pct_s"),
                ("25%", "time_to_25pct_s"),
                ("50%", "time_to_50pct_s"),
                ("GA median", "time_to_ga_median_s"),
            )
            censored_counts = ", ".join(
                f"{label}: {int(e1[column].isna().sum())}/{len(e1)}"
                for label, column in milestones
            )
            lines.append(f"- E1 censored time-to-threshold counts: {censored_counts}.")
    else:
        lines.append("- No solve results were available.")
    lines.append("")
    if not repair.empty:
        for strategy, group in repair.groupby("strategy", sort=True):
            impossible = group[group["status"] == "impossible"]
            successful = group[group["status"] != "impossible"]
            moves = successful["moved_count"].dropna().astype(float)
            reasons = sorted(
                {
                    str(reason)
                    for reason in impossible.get("impossible_reason", pd.Series(dtype=str)).tolist()
                    if str(reason).strip()
                }
            )
            status_distribution = group["status"].value_counts().sort_index().to_dict()
            level_distribution = group["level_reached"].value_counts().sort_index().to_dict()
            lines.append(
                f"- E9 {strategy}: median moves "
                f"{moves.median():.1f}" if not moves.empty else f"- E9 {strategy}: median moves n/a"
            )
            lines[-1] += (
                f" (n={len(moves)}), success {group['feasible'].mean():.2f} "
                f"({int(group['feasible'].sum())}/{len(group)}; "
                f"{int(successful['feasible'].sum())}/{len(successful)} solvable), "
                f"status={json.dumps({str(k): int(v) for k, v in status_distribution.items()})}, "
                f"levels={json.dumps({str(k): int(v) for k, v in level_distribution.items()})}, "
                f"impossible scenarios={impossible['scenario'].nunique()}"
                f"; reasons: {'; '.join(reasons) if reasons else 'none'}."
            )
    if diagnosis is not None and not diagnosis.empty:
        lines.append("")
        lines.append(f"## E7 diagnosis features (n={len(diagnosis)} event-run conflicts)")
        for column, label in (
            ("domain_size", "domain size"),
            ("suitable_rooms", "suitable rooms"),
            ("teacher_availability_ratio", "teacher availability ratio"),
        ):
            values = diagnosis[column].dropna().astype(float)
            if values.empty:
                continue
            lines.append(
                f"- {label}: min={values.min():.3g}, p10={values.quantile(.1):.3g}, "
                f"p25={values.quantile(.25):.3g}, median={values.median():.3g}, "
                f"p75={values.quantile(.75):.3g}, p90={values.quantile(.9):.3g}, "
                f"max={values.max():.3g}."
            )
        for column, label in (
            ("room_type", "room type"),
            ("capacity_class", "capacity class"),
            ("shared_elective", "shared elective"),
            ("is_lab_block", "three-slot lab block"),
            ("clash_day", "clash day"),
            ("clash_period", "clash period"),
            ("category", "category"),
        ):
            counts = diagnosis[column].value_counts().sort_index().to_dict()
            lines.append(f"- {label} counts: {json.dumps({str(k): int(v) for k, v in counts.items()})}.")
        class_counts = (
            diagnosis.groupby(["room_type", "capacity_class"], sort=True)
            .size()
            .to_dict()
        )
        lines.append(
            "- room type × capacity class counts: "
            + json.dumps({f"{a}/{b}": int(v) for (a, b), v in class_counts.items()})
            + "."
        )
        pressure = (
            (((manifest_payload or {}).get("datasets") or {}).get("base") or {})
            .get("stats", {})
            .get("room_pressure", {})
        )
        if pressure:
            utilization = {
                room_type: round(float(item["demanded_cells"]) / float(item["capacity_cells"]), 4)
                for room_type, item in pressure.items()
                if item.get("capacity_cells")
            }
            lines.append(f"- base room-type utilization: {json.dumps(utilization, sort_keys=True)}.")
    if teacher_tests:
        lines.append("")
        lines.append("## Per-teacher E1 fairness tests")
        lines.append(
            "Penalties are averaged across feasible E1 runs for each teacher first "
            "(36 independent teacher means), then compared with two-sided Mann–Whitney tests."
        )
        for dimension, result in teacher_tests.items():
            lines.append(
                f"- {dimension} {result['group_a']} vs {result['group_b']}: "
                f"n={result['n_a']}/{result['n_b']}, U={result['U']:.3g}, "
                f"p={result['p']:.6g}, Cliff's delta={result['cliffs_delta']:.3f} "
                f"({result['magnitude']}; {result['method']})."
            )
        lines.append(
            "T9's teacher-by-run rows are descriptive repeated observations and are not independent."
        )
    if capacity_summary:
        lines.append("")
        lines.append("## E9 scenario 13 capacity-class check")
        lines.append(
            "Counts below are event/contact-slot demands for audience >=50 and for all "
            "events requiring a capacity-55 room; available slots subtract room closures."
        )
        for phase in ("before", "after"):
            snapshot = capacity_summary[phase]
            lines.append(f"- {phase.title()}: R-107={snapshot['R-107']};")
            for room_type, values in snapshot["by_room_type"].items():
                lines.append(
                    f"  {room_type}: audience>=50 events={values['events_audience_ge_50']} "
                    f"({values['slots_audience_ge_50']} slots); cap-55 rooms="
                    f"{values['capacity_55_rooms']} / {values['capacity_55_available_room_slots']} "
                    f"room-slots; cap-55-required demand={values['slots_requiring_capacity_55']} "
                    f"({values['capacity_55_demand_utilization']:.1%}); room-type load="
                    f"{values['room_type_demand_slots']}/{values['room_type_available_room_slots']} "
                    f"({values['room_type_utilization']:.1%})."
                )
    lines.append("")
    if censored:
        lines.append("Censored runs (never reached the within-5%-of-best-known threshold): " + ", ".join(sorted(censored)))
    if excluded:
        lines.append("Excluded deterministic claims (time-cap fired): " + ", ".join(sorted(excluded)))
    lines.extend(
        [
            "",
            "## Standing caveats",
            "- Equal wall-clock and equal-evaluation comparisons answer different questions.",
            "- The GA and SA cost models differ, so evaluations per second are shown beside comparisons.",
            "- Small samples limit power; n is shown beside every comparison.",
            "- E5 comparisons are exploratory and should not be described as conclusive.",
            "- Results come from one synthetic dataset family.",
            "",
        ]
    )
    return "\n".join(lines)


def write_summary(
    out_dir: Path,
    numbers: dict[str, Any],
    report: str,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "numbers.json").write_text(json.dumps(numbers, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "numbers.md").write_text(_numbers_markdown(numbers), encoding="utf-8")
    (out_dir / "analysis_report.md").write_text(report, encoding="utf-8")


__all__ = ["build_analysis_report", "build_numbers", "write_summary"]
