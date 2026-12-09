"""One-page numbers and the auto-generated analysis report draft."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from timetabler.experiments.analysis.stats import summarize


def _entry(value: Any, source: str, n: int) -> dict[str, Any]:
    return {"value": value, "source": source, "n": int(n)}


def build_numbers(
    results: pd.DataFrame,
    repair: pd.DataFrame,
    *,
    manifest_payload: dict[str, Any] | None = None,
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
        for scale, group in results[results["experiment"] == "e4"].groupby("dataset_id", sort=True):
            for algorithm, frame in group.groupby("algorithm", sort=True):
                numbers["headline"][f"e4.{scale}.{algorithm}.runtime_mean"] = _entry(
                    float(frame["runtime_s"].mean()), "T3", len(frame)
                )
        for mode, group in e1.groupby("budget_mode", sort=True):
            ga = group[group["algorithm"] == "ga"]["total_cost"].astype(float)
            sa = group[group["algorithm"] == "sa"]["total_cost"].astype(float)
            numbers["headline"][f"e6.{mode}.ga_median"] = _entry(float(ga.median()), "T5", len(ga))
            numbers["headline"][f"e6.{mode}.sa_median"] = _entry(float(sa.median()), "T5", len(sa))
    if not repair.empty:
        for strategy, group in repair.groupby("strategy", sort=True):
            numbers["headline"][f"e9.{strategy}.moves_median"] = _entry(
                float(group["moved_count"].median()), "T8", len(group)
            )
            numbers["headline"][f"e9.{strategy}.success_rate"] = _entry(
                float(group["feasible"].mean()), "T8", len(group)
            )
            numbers["headline"][f"e9.{strategy}.runtime_median"] = _entry(
                float(group["runtime_s"].median()), "T8", len(group)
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
    else:
        lines.append("- No solve results were available.")
    lines.append("")
    if not repair.empty:
        for strategy, group in repair.groupby("strategy", sort=True):
            lines.append(
                f"- E9 {strategy}: median moves {group['moved_count'].median():.1f}, "
                f"success {group['feasible'].mean():.2f} (n={len(group)})."
            )
    lines.append("")
    if censored:
        lines.append("Censored runs (never reached the time-to-5% threshold): " + ", ".join(sorted(censored)))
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
