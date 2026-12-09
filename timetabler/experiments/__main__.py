"""Command-line entry point for Spec 7 experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .integrity import preflight, replay, report_pack, status_summary, verify_results
from .runner import print_dry_run, run_suite


def _parse_seeds(value: str) -> list[int]:
    seeds: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            seeds.update(range(int(start), int(end) + 1))
        else:
            seeds.add(int(part))
    return sorted(seeds)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-dir", default="results", help="result directory")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m timetabler.experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment suite")
    run.add_argument("--suite", default="all", choices=["all", "core", "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9"])
    run.add_argument("--workers", type=int, default=None)
    run.add_argument("--budget-s", type=float, default=60.0)
    run.add_argument("--eval-budget", type=int, default=30_000)
    run.add_argument("--seeds", type=_parse_seeds, default=None)
    run.add_argument("--results-dir", default="results")
    run.add_argument("--force", action="store_true")
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--allow-dirty", action="store_true")
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--no-analyze", action="store_true")
    run.add_argument("--stress-base-s", type=float, default=5.0)
    run.add_argument("--stress-scale-s", type=float, default=10.0)
    run.add_argument("--resolve-evals", type=int, default=20_000)

    analyze = sub.add_parser("analyze", help="verify and build report assets")
    _add_common(analyze)
    analyze.add_argument("--skip-verify", action="store_true")

    status = sub.add_parser("status", help="show progress from results/")
    _add_common(status)

    flight = sub.add_parser("preflight", help="collect and save pre-run evidence")
    _add_common(flight)
    flight.add_argument("--suite", default="all")
    flight.add_argument("--workers", type=int, default=2)
    flight.add_argument("--no-calibrate", action="store_true")

    verify = sub.add_parser("verify-results", help="re-verify every stored record")
    _add_common(verify)

    replay_parser = sub.add_parser("replay", help="replay deterministic runs")
    _add_common(replay_parser)
    replay_parser.add_argument("--n", type=int, default=3)

    pack = sub.add_parser("report-pack", help="collect report assets")
    _add_common(pack)
    pack.add_argument("--out", default=None)
    pack.add_argument("--archive-runs", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command

    if command == "run":
        summary = run_suite(
            args.suite,
            workers=args.workers,
            budget_s=args.budget_s,
            eval_budget=args.eval_budget,
            seeds=args.seeds,
            results_dir=args.results_dir,
            force=args.force,
            allow_dirty=args.allow_dirty,
            smoke=args.smoke,
            analyze=not args.no_analyze,
            retry_failed=args.retry_failed,
            dry_run=args.dry_run,
            resolve_evals=500 if args.smoke else args.resolve_evals,
            stress_base_s=args.stress_base_s,
            stress_scale_s=args.stress_scale_s,
            command=" ".join(sys.argv),
        )
        if args.dry_run:
            print_dry_run(summary)
            return 0
        print(json.dumps(summary.as_dict(), indent=2))
        return 1 if summary.failed else 0

    if command == "analyze":
        from .analysis.pipeline import analyze_results

        outcome = analyze_results(args.results_dir, skip_verify=args.skip_verify)
        verification = outcome.get("verification")
        if verification is not None and not verification.get("ok", True):
            print("verification failed", file=sys.stderr)
            return 1
        print(f"wrote analysis assets under {Path(args.results_dir)}")
        return 0

    if command == "status":
        print(json.dumps(status_summary(args.results_dir), indent=2))
        return 0

    if command == "preflight":
        payload = preflight(
            args.results_dir,
            suite=args.suite,
            workers=args.workers,
            calibrate=not args.no_calibrate,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if command == "verify-results":
        report = verify_results(args.results_dir)
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        return 0 if report.ok else 1

    if command == "replay":
        report = replay(args.results_dir, n=args.n)
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        return 0 if report.ok else 1

    if command == "report-pack":
        result = report_pack(
            args.results_dir,
            args.out,
            archive_runs=args.archive_runs,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
