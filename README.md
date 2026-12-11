# Intelligent University Timetable Scheduling

Assignment 3 (Complex Computing Problem) — automated university timetable
scheduling with a Genetic Algorithm and Simulated Annealing.

The repository implements **Specs 1–6**:
deterministic event expansion, legal domains, solution/move primitives,
constraint evaluation, independent verification, comparable Genetic Algorithm
(GA) and Simulated Annealing (SA) solvers using shared infrastructure, and a
minimal-perturbation repair engine with versions and diff export, plus a five-page
Streamlit GUI with run history, exports, repair and analytics.

## Setup

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the GUI

```bash
streamlit run app/Home.py
```

The five pages guide the workflow: load/validate data, solve with GA or SA,
view/export a verified timetable, repair a disruption, then inspect run history,
fairness and utilisation. Solver runs are saved as JSON plus a history CSV under
`runs/`; uploaded datasets are snapshotted there so their runs can be reopened.
On hosted deployments, `runs/` is ephemeral—download any records you need.
Set `TIMETABLER_HOSTED=1` to enable the hosted compute caps and
`TIMETABLER_RUNS_DIR` to choose a different run-record location.

Recreate the reproducible upload demo bundles with:

```bash
python scripts/make_demo_assets.py
```

The script writes `data/demo_defects.zip` and `data/demo_fixed.zip`.

## Generate the datasets

```bash
python -m timetabler.data.generator
```

This deterministically writes:

```text
data/
├── base/          # 105 courses, 16 sections, 36 teachers, 13 rooms
├── scaled_50/     # 50% problem size
├── scaled_150/    # 150% problem size
└── data_description.md
```

Each dataset directory contains the CSVs plus `config.json` and its own
`data_description.md`.

## Validate a dataset

```python
from timetabler.data import load_dataset

dataset, report = load_dataset("data/base")
print(report.is_valid, report.error_count, report.warn_count, report.info_count)
```

`load_dataset` accepts either a directory or a `.zip` archive. It reports every
structural and feasibility issue in one pass; `dataset` is `None` whenever the
report contains an error.

## Experiments and report assets (Spec 7)

The reproducible experiment pipeline lives in `timetabler/experiments/`. It runs
E1–E9, verifies every stored timetable independently, writes T0–T9 and F1–F9,
and produces the report assets in one command:

```bash
python -m timetabler.experiments preflight --results-dir results
python -m timetabler.experiments run --suite all --workers 4
python -m timetabler.experiments verify-results --results-dir results
python -m timetabler.experiments replay --n 3 --results-dir results
python -m timetabler.experiments report-pack --results-dir results
```

Use `--dry-run` to print the per-experiment task counts and sequential estimate
without running anything, and `--smoke` for a short end-to-end rehearsal into
`results_smoke/`. A normal pass refuses to start on a dirty git tree or a changed
solver hash unless `--allow-dirty` is passed. Progress is one line per run; a
separate terminal can run `python -m timetabler.experiments status`.

Outputs are written under the chosen results directory:

```text
results/
├── results.csv, repair_results.csv, failures.csv
├── manifest.json, preflight.json, numbers.json, captions.md
├── analysis_report.md
├── runs/                 # JSON records, history CSVs, dataset snapshots
├── tables/               # T0–T9 as .csv, .md and .tex
└── figures/              # F1–F9 as 300 dpi .png plus .json
```

`report-pack` copies the tables, figures, captions, numbers and report into
`results/report/`; add `--archive-runs` to include the raw records as a ZIP.
The real pass is a separate step and has not been started. No advisor meeting
was held, so `docs/decisions.md` records the final assumptions used for the
pass: no reserved blocks (S9 constant 0), a soft Friday break at slot 27
(S8 weight 20), and the repair perturbation scale 3 > 2 > 1 with
`lambda_perturbation = 20`.

## Tests

```bash
pytest
```

The tests cover:

- forbidden-import guard (no off-the-shelf solvers in `timetabler/`),
- the five injected loader defects and their row numbers,
- dirty-value normalisation,
- generator/scaler validation and determinism,
- ZIP round-tripping,
- the generator CLI,
- deterministic Spec 2 expansion/domains and the base 255-event problem,
- hard-constraint agreement between evaluation and independent verification,
- move/delta purity and seeded initialization,
- Spec 3 solver infrastructure, constructive seeding, GA operators, stop
  reasons, determinism, result schema and a tiny-dataset end-to-end run.
- Spec 4 temperature schedules/calibration, move selection, exact budgets,
  reheating/stagnation, warm starts/locked events, determinism and SA result
  verification.
- Spec 5 disruption construction/preview/purity, incremental perturbation and
  neighbourhoods, Levels 1–3 and rollback, fail-safe partial/impossible results,
  byte-for-byte unchanged-event checks, versions/diff/CSV, random scenarios and
  full-resolve baselines.
- Spec 6 event penalty explanations, JSON run registry/fingerprints, fairness,
  upload safety, solver controller, grid exports, static security guards and
  Streamlit page smoke tests.
- Spec 7 suite definitions/counts, statistics against scipy/hand calculations,
  result schemas, tables/figures/report assets, dry-run determinism, resume and
  retry, independent `verify-results`, deterministic `replay`, tampered-placement
  detection, preflight and the slow end-to-end smoke pipeline.

The 60-second base integration test is marked `slow`:

```bash
pytest -m "not slow"   # fast suite
pytest                 # includes the slow base integration run
```

## Public data API

```python
from timetabler.data import (
    Dataset,
    load_dataset,
    generate_base_dataset,
    scale_dataset,
    export_dataset,
)
```

- `load_dataset(source) -> (Dataset | None, ValidationReport)`
- `generate_base_dataset(seed=42) -> Dataset`
- `scale_dataset(base, factor, seed=42) -> Dataset` for `factor in {0.5, 1.0, 1.5}`
- `export_dataset(dataset, out_dir) -> Path`

## Build and evaluate a problem

```python
from timetabler.data import load_dataset
from timetabler.model import build_problem, random_solution, verify
from timetabler.constraints import evaluate

dataset, report = load_dataset("data/base")
if dataset is None:
    raise ValueError(report)
problem = build_problem(dataset)
solution = random_solution(problem, seed=42)
cost = evaluate(problem, solution)
verification = verify(problem, solution)
```

`evaluate` is the shared objective used by later solvers. `verify` independently
rechecks feasibility before a timetable is treated as final. `delta` and
`delta_total` recompute only affected entities and resource/slot cells;
`_delta_reference` retains the full-recompute oracle. Arbitrary custom H10 rules
fall back to that oracle because their dependencies are user-defined.

The seeded greedy/min-conflicts feasibility witness reaches `HV == 0` on
`data/base`. Spec 2 acceptance tests compare all five move kinds on random and
near-feasible schedules and exercise 5,000 chained in-place moves with undo.

## Solve a timetable (GA or SA)

```python
from timetabler.data import load_dataset
from timetabler.model import build_problem, verify
from timetabler.solvers import solve

dataset, report = load_dataset("data/base")
if dataset is None:
    raise ValueError(report)
problem = build_problem(dataset)

result = solve(
    problem,
    {"population": 50, "time_budget_s": 60},
    seed=0,
)
print(result.stop_reason)                  # time_budget
print(result.best_cost.hard_violations)    # 0 means feasible
print(result.best_cost.total)              # soft cost
print(result.verification.is_feasible)     # independent check
print(result.evaluations, result.full_evaluations, result.delta_evaluations)
```

`solve` remains the public GA entry point. SA has the matching frozen signature
through `solve_sa`; its `DEFAULT_PARAMS` (also available as `sa.DEFAULT_PARAMS`)
set `cooling="budget"` and `max_evaluations=75000`:

```python
from timetabler.solvers import sa, solve_sa

sa_result = solve_sa(problem, {}, seed=0)
print(sa_result.stop_reason)                 # max_evaluations
print(sa_result.best_cost.hard_violations)   # 0 means feasible
print(sa_result.best_cost.total)             # soft cost when feasible
print(sa_result.extra["schedule"])           # T0, Tmin, reheats, final temperature
```

`sa.solve_from(...)` additionally supports `initial_solution` and
`movable_events` for warm-started restricted search. Events outside
`movable_events` remain unchanged, including as swap partners.

`SolveResult` carries the best solution, a freshly recomputed cost and
verification, the sampled history, evaluation counts, stop reason, first-feasible
metadata and `extra` (initial-population stats, operator stats, per-phase
timing). `result.to_dict()` is JSON-safe and contains no placements.

### Warm start

`solve_from` keeps the frozen `solve` signature and adds a keyword-only
population:

```python
from timetabler.solvers import solve_from

warm = solve_from(
    problem,
    {"population": 50, "max_evaluations": 20_000},
    seed=1,
    initial_population=[result.best_solution],
)
```

Warm-start solutions are used first; the population is padded with fresh
constructive/random individuals or truncated to `population`.

### Parameters and callbacks

`DEFAULT_PARAMS` is the authoritative default table (also used by the future GUI
parameter panel). `resolve_params(None)` returns it; unknown or out-of-range
keys raise `ValueError`. The algorithm defaults are recorded in
`docs/decisions.md` (A1–A5), including the profile-driven choice of
`population = 50` and `repair_fraction = 0.5`.

```python
from timetabler.solvers import ProgressEvent, solve

def on_progress(event: ProgressEvent) -> bool:
    print(event.step, event.best_hv, event.best_cost)
    return True   # False stops the run; None also continues

solve(problem, {"population": 50, "max_evaluations": 5_000}, seed=0, callback=on_progress)
```

Stop reasons are `max_generations`, `time_budget`, `max_evaluations`,
`stagnation` and `callback_stop`. `max_evaluations = N` stops with exactly `N`
counted evaluations. Runs stopped by a wall-clock budget are flagged
`deterministic=False`; use `evals_to_first_feasible` as the reproducible twin of
`time_to_first_feasible_s`.

### Profiling

```bash
python scripts/profile_ga.py --time-budget 60
```

The script is intentionally not a pytest test (wall-clock assertions are flaky
in CI). It prints generations reached for populations 50 and 100, per-phase
timing, constructive-seeding HV, the first feasible generation, the
`repair_fraction` sweep and the 10-seed feasibility result; pass `--json-out` to
save the raw numbers. The measured report lives in `docs/decisions.md`.

For SA, run the profile harness on an otherwise idle machine:

```bash
python scripts/profile_sa.py --time-budget 60 --budget-seeds 3 --seeds 10 --jobs 8
```

The three sequential single-process runs derive B7's evaluation default; the
parallel seed sweep checks feasibility/quality. With the measured data in
`docs/decisions.md`, B7 is `max_evaluations=75000`. SA reports counted delta
evaluations separately from throughput because one SA delta is much cheaper
than one GA full evaluation; equal wall-clock is the headline comparison.

## Repair a disrupted timetable (Spec 5)

Repair is GUI-free and reuses the same `Problem`, evaluator, moves and
verifier as GA and SA. It tries Level 1 local reinsertion, then Level 2 ejection,
then bounded Level 3 SA, returning the best state seen:

```python
from timetabler.repair import (
    VersionStore,
    diff_to_csv,
    repair,
    room_closed,
    teacher_unavailable,
)

disruption = teacher_unavailable(dataset, "Faculty 07", days=["Tue"])
result = repair(problem, solution, disruption, seed=0)

print(result.status, result.level_reached)   # repaired / partial / impossible / no_op
print(result.moved_count, result.perturbation, result.delta_soft)
print(diff_to_csv(result.changes))

store = VersionStore(problem, solution)
store.apply(result)                           # repaired/no_op only
store.undo()
store.redo()
```

Key result fields and guarantees:

- `changes` is an exact `diff_solutions` diff vs the baseline, with
  `level`/`reason` overlaid by the repair path.
- Every event not in `changes` keeps its baseline placement byte-for-byte.
- `repair_cost = cost_after.total + lambda_perturbation * perturbation`.
- `status="impossible"` returns pre-check issues or empty-domain explanations
  without running a solver; `status="partial"` returns the best state,
  `unplaceable` reasons and `suggested_action="full_resolve"`.
- `deterministic` is false only when a wall-clock cap decided something.

`full_resolve(problem, baseline, disruption, algorithm="sa", warm_start=True)`
is the E9 baseline. `random_disruption(problem, solution, rng, ...)` draws
seeded, non-empty teacher/room disruptions. `apply_disruption` is pure, and
`VersionStore` keeps immutable snapshots with monotonic version numbers.

Repair profiling (not a pytest test):

```bash
python scripts/profile_repair.py
```

The measured 10 teacher-day + 10 room-day results and the reduced-budget
repair-vs-full-resolve comparison are in `docs/decisions.md` §11. The fast
suite includes Level 1–3, rollback, result arithmetic, byte-for-byte and
determinism tests; the 20-scenario base run is marked `slow`.
