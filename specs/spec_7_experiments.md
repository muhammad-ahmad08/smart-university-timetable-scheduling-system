# Spec 7: Experiments, Statistical Analysis, Figures/Tables & Reproducibility Pipeline

- **Module Path:** `timetabler/experiments/` (extends `registry.py` and `fairness.py` from Spec 6)
- **Target Timeline:** code Week 2–3 (can start now); **full experiment pass Week 3, Days 15–17**, only after the advisor meeting and the code freeze (see §3)
- **Depends on:** Spec 1 (`load_dataset`, `scale_dataset`), Spec 2 (`build_problem`, `reweight`, `PROFILES`, `evaluate`, `verify`, `problem_stats`), Spec 3 (`ga`), Spec 4 (`sa`), Spec 5 (`repair`, `full_resolve`, `random_disruption`), Spec 6 (`registry`, `fairness`, shared palette)
- **Dependencies:** `numpy>=1.24`, `pandas>=2.0`, `matplotlib`, `plotly` (GUI figure JSON), **`scipy` for statistical tests only** (PRD §3.3; imported in exactly one module), `pytest`. Zero forbidden solver libraries.
- **Consumed by:** the report (Task 4 and Task 5 evidence), the GUI Analytics tab (Spec 6), the demo video

---

## 1. Objective & Scope

One command reproduces every number, table and figure in the report (PRD §1.5, §6):

```text
python -m timetabler.experiments run --suite all
```

This spec delivers:

1. **A headless, seeded, resumable experiment runner** with process isolation, equal-budget comparisons (wall-clock **and** evaluations) and a frozen-code guard.
2. **The nine required experiments E1–E9** (baseline, convergence, runtime, scalability, parameter sensitivity, robustness with statistics, error analysis, objective trade-off, repair evaluation), plus the fairness analysis for Task 5.
3. **Statistics** (Mann–Whitney U, Cliff's delta, bootstrap confidence intervals, Holm correction, Wilcoxon signed-rank) with the small-sample caveats built in.
4. **Tables** (CSV + Markdown + LaTeX) and **figures** (PNG at 300 dpi + Plotly JSON for the GUI) generated *only* from `results.csv`, `repair_results.csv` and history files, never by hand.
5. **Integrity tooling:** `verify-results` (re-verifies every stored timetable independently), `replay` (re-runs deterministic runs bit-for-bit), `preflight`, `status`, `report-pack`.

**Non-goals:** new solver logic, the optional off-the-shelf benchmark E10 (P2; `benchmarks/` is a separate, clearly labelled script and is not part of this spec's acceptance), report writing.

**Principle:** the experiment layer *measures*; it never changes how an algorithm behaves. Every algorithm parameter used here is passed through the solver's own `resolve_params`.

---

## 2. File Structure

```text
timetabler/experiments/
├── __init__.py          # exports run_suite, analyze, load_results, RunSpec, SEEDS
├── __main__.py          # CLI: run | analyze | status | preflight | verify-results | replay | report-pack
├── registry.py          # (Spec 6) + optional run_id argument on save_run (see §3)
├── fairness.py          # (Spec 6) + group summaries used by T9
├── style.py             # SHARED palette, rcParams, caption template (imported by app/config.py too)
├── datasets.py          # dataset id -> Dataset ("base", "scaled_50", "scaled_150"), cached per process
├── suites.py            # RunSpec/BudgetSpec + definitions of E1..E9 (pure data, no I/O)
├── runner.py            # stage scheduler, process pool (spawn, one task per process), resume, failures
├── worker.py            # run_solve_task(), run_repair_task(): the code that executes in the child process
├── results.py           # results.csv / repair_results.csv schema, append, load, derived columns
├── manifest.py          # git commit/dirty flag, solver-code hash, environment, machine info, calibration
├── analysis/
│   ├── __init__.py
│   ├── stats.py         # the ONLY module that imports scipy
│   ├── curves.py        # history alignment, convergence aggregation, time-to-X metrics
│   ├── diagnosis.py     # E7 conflict diagnosis rules
│   ├── tables.py        # T0..T9 -> CSV / Markdown / LaTeX + captions
│   ├── figures.py       # F1..F9 -> PNG (300 dpi) + Plotly JSON
│   └── summary.py       # analysis_report.md and numbers.json (every headline number, one source)
└── integrity.py         # verify_results(), replay()

results/                               # outputs (summaries committed; results/runs/ archived, see decision X9)
├── results.csv  repair_results.csv  failures.csv  manifest.json
├── runs/                              # one JSON + history CSV per run (Spec 6 format)
├── tables/                            # T0..T9 as .csv .md .tex
├── figures/                           # F1..F9 as .png and .json
├── captions.md  analysis_report.md  numbers.json
└── logs/

tests/
├── test_experiments_stats.py          # stats, curves, pareto, diagnosis (pure)
├── test_experiments_suites.py         # suite definitions and fair-comparison invariants
├── test_experiments_runner.py         # runner, resume, failures, freeze guard (stubbed solvers)
├── test_experiments_outputs.py        # tables, figures, results schema, scipy confinement, palette
└── test_experiments_pipeline.py       # @slow: --smoke end to end, verify-results, replay
```

---

## 3. Required Additions to Earlier Specs & Pre-Run Conditions

1. **Spec 6, `registry.save_run(..., run_id: str | None = None)`** (additive): experiments use **deterministic** ids so a run can be recognised and skipped on resume: `run_id = f"exp-{experiment}-{algorithm}-{config_key}-s{seed}"` (the algorithm is part of the id, otherwise a GA run and its SA twin would collide; `config_key` must also encode the budget mode, the dataset id and, for stress runs, the budget, so ids are unique across the whole suite). With `None` the Spec 6 timestamped id is used. `RunRecord.extra` carries `{"experiment", "config_key", "budget_mode", "suite", "stress"}`.
2. **Spec 6 shared palette:** `app/config.py` imports its colours from `timetabler/experiments/style.py` (single source of truth for GA/SA colours across GUI and figures).
3. **`scipy` and `matplotlib`** pinned in `requirements.txt`. `test_no_forbidden_imports.py` is extended: `scipy` is allowed **only** in `timetabler/experiments/analysis/stats.py`.
4. **Early-stop switches must be settable** (check, fix in Spec 3/4 only if needed): GA `stagnation_generations` accepts a very large value (use `100000`); SA `stagnation_steps=None` disables stagnation. Experiments disable early stopping so that both algorithms consume their full budget (decision X3).
5. **Pre-run conditions (the code-freeze rule, PRD §6.4):** the full pass must not start until
   - the advisor meeting has settled the open rules (reserved blocks, Friday break, the repair penalty scale) and `docs/decisions.md` records the answers and the final `TimetableConfig` flags;
   - the working tree is clean and the algorithm code is frozen. The runner **refuses** to start on a dirty tree (`--allow-dirty` only for smoke tests) and stores `git_commit` and a `solver_code_hash` (SHA-256 over all files under `timetabler/model`, `constraints`, `solvers`, `repair`) in the manifest and in every run record. `analyze` warns if one results file mixes several hashes.
   - `preflight` has been run and its output saved (§8.5).

---

## 4. Experiment Definitions (`suites.py`)

### 4.1 Run specification (frozen dataclasses)

```python
@dataclass(frozen=True)
class BudgetSpec:
    mode: Literal["time", "evals"]
    time_s: float | None            # time mode: the budget; evals mode: a safety cap (default 300 s)
    evals: int | None               # evals mode: the budget

@dataclass(frozen=True)
class RunSpec:
    experiment: str                 # "e1" ... "e9"
    config_key: str                 # must encode budget mode + dataset where they vary, e.g. "default-time60-base", "default-evals30000-scaled_150", "pop100-time30-base", "alpha0.99-time30-base", "w_s1x4_s3x1-time30-base", "stress-time5-base", "timing-serial-time60-base"
    task: Literal["solve", "repair"]
    algorithm: Literal["ga", "sa"]
    dataset_id: str                 # "base" | "scaled_50" | "scaled_150"
    seed: int
    budget: BudgetSpec
    params_overrides: dict          # merged over the solver defaults AFTER the budget block
    weights_profile: str            # "balanced" | "student_centric" | "faculty_centric"
    weight_multipliers: dict[str, float]    # e.g. {"S1": 4.0}; applied on top of the profile
    stress: bool = False
    stage: int = 0                  # stage 0: independent solves; stage 1: E9 repair tasks (need the baseline); stage 2: E3 serial timing check (executed with workers=1, after all other stages)
    @property
    def run_id(self) -> str         # f"exp-{experiment}-{algorithm}-{config_key}-s{seed}"
```

### 4.2 Budget blocks (decision X3) and equal-budget rule

| Mode | GA params added | SA params added | Meaning |
| :--- | :--- | :--- | :--- |
| `time` (**headline**) | `time_budget_s=T, generations=100000, max_evaluations=None, stagnation_generations=100000` | `time_budget_s=T, max_evaluations=None, max_iterations=None, stagnation_steps=None` | Equal wall-clock; SA's budget schedule is time-driven, so runs are flagged `deterministic=False` |
| `evals` (secondary, deterministic) | `max_evaluations=N, time_budget_s=cap, generations=100000, stagnation_generations=100000` | `max_evaluations=N, time_budget_s=cap, stagnation_steps=None` | Equal evaluations; fully reproducible |

Defaults: `T = 60 s` (E1–E4, E6–E7 headline), `T = 30 s` (E5, E8, "short runs", PRD §6.4), `N = 30,000` evaluations (about 60 s for the GA, about 25 s for SA at Spec 3/4's measured speeds; configurable with `--eval-budget`).

**Fair-comparison invariants (tested on the suite definitions, §12):** every GA run has an SA twin with the **same** dataset, seed, weights profile and multipliers, and budget mode and value; no solver parameter other than the algorithm's own is changed except the budget block; every parameter dict passes `resolve_params`. Because one GA full evaluation costs about 6–7 ms and one SA delta evaluation about 0.5 ms, `evals` mode gives SA much less wall-clock; the report must present **time mode as the headline** and `evals` mode as the secondary view, and show evaluations per second beside every comparison.

### 4.3 The experiments

All seeds are fixed and published: `SEEDS = tuple(range(10))`; E5 uses seeds 0–4, E8 uses seeds 0–2, E9 scenario seeds 0–19.

| Exp | Design | Runs | Output |
| :--- | :--- | :--- | :--- |
| **E1 Baseline** | GA vs SA on `base`, default params, seeds 0–9, **both budget modes** (time 60 s; evals N) | 2 algos x 10 seeds x 2 modes = **40** | T1, plus fairness T9 |
| **E2 Convergence** | uses the E1 histories (no new runs) | 0 | F1 |
| **E3 Runtime** | uses E1 runs: time and evaluations to first feasible, to within 5% of best known, and at the fixed budget; plus a serial timing check (below) | 0 + **6** | T2, F2 |
| **E4 Scalability** | `scaled_50`, `base`, `scaled_150`; `evals` mode; same params; seeds 0–9 (base reuses E1 evals runs) | 2 x 10 x 2 new scales = **40** | T3, F3 |
| **E5 Sensitivity** | one-factor-at-a-time, 30 s time mode, seeds 0–4 (levels below) | GA 11 configs x 5 = 55; SA 9 configs x 5 = 45 = **100** | T4, F4 |
| **E6 Robustness** | statistics on E1 (both modes): mean, SD, median, min, max, feasibility rate, Mann–Whitney U, Cliff's delta, bootstrap CI | 0 | T5, F5 |
| **E7 Error analysis** | all runs' `hard_by_type`; **stress runs** where infeasibility actually occurs: `base` at 5 s and `scaled_150` at 10 s (time mode), seeds 0–9 | 2 algos x 2 x 10 = **40** | T6, F6 |
| **E8 Trade-off** | SA, 30 s: S1 multiplier {0.25, 1, 4} x S3 multiplier {0.25, 1, 4} (9 runs/seed) plus S6 multiplier {0, 0.25, 4} (3 more), seeds 0–2 | 12 x 3 = **36** | T7, F7 (Pareto flags) |
| **E9 Repair** | baseline timetable (SA, default, evals mode, seed 0), then 20 random disruptions (10 teacher, 10 room): `repair` vs `full_resolve` warm and cold at `resolve_evals = 20,000` | 1 + 20 scenario tasks | T8, F8 |

**E3 serial timing check:** parallel execution slows individual runs. The check re-runs E1 time-mode seeds 0–2 for both algorithms with `workers=1` and reports the ratio of evaluations per second (parallel / serial). If the ratio is below 0.8 the report states that the wall-clock numbers come from a loaded machine.

**E5 levels** (defaults first; budget 30 s time mode; a `default` config is re-run at 30 s so the control has the same budget):

- **GA:** `population` {50 (default), 100, 200}; `p_m` {0.005, 0.02 (default), 0.05}; `p_c` {0.6, 0.8 (default), 0.95}; `repair_fraction` {0, 0.25, 0.5 (default)}; `elite_frac` {0, 0.05 (default)}; `selection` {tournament (default), roulette}.
- **SA:** `cooling="geometric"` with `alpha` {0.99, 0.995, 0.999, 0.9995} (`final_temperature` recorded: these runs usually end hot, so the interpretation must say so); `t0_accept` {0.3, 0.8 (default), 0.95} (T_0 sensitivity expressed through the calibration target); `conflict_bias_q` {0, 0.5 (default)}; `max_reheats` {0, 2 (default)}.

**E7 diagnosis** is rule-based and deterministic (`analysis/diagnosis.py`). For each event involved in a hard violation of an infeasible final solution it computes features from the `Problem`: domain size, the teacher's availability ratio (available / demanded slots), whether it is a 3-slot lab block, whether it is a shared elective (more than one section), and the number of suitable rooms. Category = the first matching rule in this order: `shared_elective_capacity` (shared elective and at most 4 suitable rooms), `lab_block_bottleneck` (lab block with a small domain), `tight_teacher_availability` (ratio below 1.5), `room_scarcity` (at most 2 suitable rooms), else `other`. Thresholds are constants in the module and listed in the table caption.

---

## 5. Runner (`runner.py`, `worker.py`)

### 5.1 Behaviour

```python
def run_suite(suite: str, *, workers: int | None, budget_s: float, eval_budget: int,
              seeds: Sequence[int] | None, results_dir: Path, force: bool = False,
              allow_dirty: bool = False, smoke: bool = False, analyze: bool = True,
              retry_failed: bool = False, dry_run: bool = False) -> RunSummary
```

- **Plan:** expand the requested suites into `RunSpec`s (deduplicating shared runs, for example E1's evals runs reused by E4), shuffle each stage with a fixed seed (`12345`) so GA and SA tasks interleave across time, then execute stage by stage (stage 1, E9 repair, waits for the stage 0 baseline).
- **Process model (decision X4):** `ProcessPoolExecutor` with the **`spawn`** start method, `max_tasks_per_child=1`, `workers` defaulting to `max(1, cpu_count // 2)`. Each run therefore executes in a fresh process: no state leaks between runs, results do not depend on scheduling order, and a crashing run cannot poison the pool. The worker initialiser sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` to `1`.
- **Worker (`run_solve_task`):** load the dataset (`datasets.py`), `build_problem`, apply the weights (`reweight` with profile and multipliers), merge params (solver defaults, then budget block, then overrides, then `resolve_params`), call `ga.solve`/`sa.solve`, `save_run(source="experiment", run_id=spec.run_id, runs_dir=results/runs)`, and return one `results.csv` row (§6) to the parent. Workers **never write** `results.csv`; the **parent is the single writer** (append, flush, fsync per row), so there are no write races.
- **Resume / idempotence:** a task whose `run_id` already has both a record file and a `results.csv` row is skipped. `--force` reruns everything; `--retry-failed` reruns only entries in `failures.csv`. A truncated last line in `results.csv` (power loss) is tolerated on load and re-run.
- **Failures:** a task exception is caught in the worker (including `AssertionError` from the solver's evaluate/verify check) and returned as a failure; the parent appends it to `failures.csv` (run id, exception, traceback) and continues. A `BrokenProcessPool` rebuilds the pool once and marks in-flight tasks as failed. The final summary prints counts and exits non-zero if any task failed.
- **Safety cap:** every `evals`-mode run also has a wall-clock cap (`time_s`, default 300 s); if it fires, `deterministic=False` and `stop_reason="time_budget"` appear in the row and the analysis excludes such runs from deterministic claims (and lists them).
- **Progress and ETA:** one line per finished run (`[37/204] e5 ga pop100 s2 HV=0 soft=11.3 61.0 s`), an ETA from the median runtime of finished tasks, and `status` shows the same from `results/` at any time.

### 5.2 Machine calibration (before a full pass)

`manifest.calibrate_machine(workers)`: run SA for a fixed 3 s on `base` once serially and then in `workers` concurrent processes; record evaluations per second for both and the slowdown ratio. A ratio below 0.8 prints a warning ("reduce --workers"); the numbers go into the manifest and Table T0.

### 5.3 Manifest (`results/manifest.json`)

`git_commit`, `git_dirty`, `solver_code_hash`, `python`, `numpy`, `pandas`, `scipy`, `matplotlib` versions, platform, CPU model and count, `workers`, budgets (`T`, `T_short`, `N`, `resolve_evals`), seeds, the dataset fingerprints (`registry.dataset_fingerprint`) and `TimetableConfig` flags (`friday_break_is_hard`, `reserved_blocks`, weights), calibration results, suite list, start/end time, counts of runs and failures. One manifest per full pass; partial reruns append a `history` list entry instead of overwriting.

---

## 6. Results Tables on Disk (`results.py`)

### 6.1 `results/results.csv` (one row per solve run; columns in this fixed order)

`run_id, experiment, config_key, factor, level, algorithm, dataset_id, scale, seed, budget_mode, time_budget_s, max_evaluations, weights_profile, weight_multipliers, hard_violations, h1, h2, h4, h10, soft_total, total_cost, feasible, s1..s11 (normalised), w1..w11 (weighted), runtime_s, evaluations, full_evaluations, delta_evaluations, evals_per_s, stop_reason, deterministic, time_to_first_feasible_s, evals_to_first_feasible, time_to_5pct_s, evals_to_5pct, iterations_or_generations, final_temperature, reheats, student_score, teacher_score, verified, stress, solver_code_hash, params_json`

- `factor` / `level` describe E5 and E8 sweeps (for example `factor=population, level=100`); empty elsewhere.
- `soft_total` is the weighted soft sum (`total_cost - hard_penalty`); `total_cost` includes the hard penalty.
- `student_score = S1 + S2 + S5 + S7` and `teacher_score = S3 + S6`, **normalised** terms with equal weights (not the weighted sum), so runs with different weights remain comparable (decision X6).
- `time_to_5pct_s` / `evals_to_5pct` are filled by `curves.py` after all runs of a dataset exist (they need the best-known value); empty (censored) if never reached.
- `verified` is `True` only if the independent `verify` on the stored placements agrees (set by `verify-results`; the worker sets it from the solver's own final verification).
- `hard_*` columns and `soft_total` come from the **from-scratch** final evaluation inside `SolveResult`, never from incremental state.

### 6.2 `results/repair_results.csv` (E9; one row per scenario x strategy)

`scenario, scenario_seed, kind, scope, entity_id, n_slots, strategy ("repair" | "full_resolve_warm" | "full_resolve_cold"), status, level_reached, affected_events, moved_count, neighbourhood_size, moved_fraction, perturbation, soft_before, soft_after, delta_soft, repair_cost, feasible, runtime_s, evaluations, deterministic, run_id`

### 6.3 `failures.csv`

`run_id, task, exception, traceback, timestamp`

---

## 7. Analysis (`analysis/`)

### 7.1 Statistics (`stats.py`, the only scipy importer; decision X7)

```python
def summarize(x: Sequence[float]) -> dict          # n, mean, sd (ddof=1), median, q1, q3, min, max
def mann_whitney(a, b) -> dict                     # U, p (two-sided, scipy "auto" method), n_a, n_b, cliffs_delta, magnitude
def cliffs_delta(a, b) -> float                    # (#a>b - #a<b) / (n_a * n_b)
def delta_magnitude(d: float) -> str               # |d| < 0.147 negligible, < 0.33 small, < 0.474 medium, else large
def bootstrap_ci(a, b, stat="median_diff", n_boot=10000, alpha=0.05, seed=0) -> tuple[float, float]
def holm(pvalues: Sequence[float]) -> list[float]  # step-down adjusted p-values
def wilcoxon_signed(a, b) -> dict                  # paired; zero differences handled ("wilcox"), n_eff reported
```

Rules:
- **Primary test (E6):** two-sided Mann–Whitney U on `total_cost` (hard penalty included, so infeasible runs are penalised rather than dropped), GA vs SA, per budget mode; effect size Cliff's delta with its magnitude label; 95% bootstrap CI of the median difference (seeded). Soft cost among **feasible** runs only is reported as a second, clearly labelled comparison with its `n`.
- **Multiplicity:** Holm correction over the two budget modes (E6) and over the three scales (E4); E5 comparisons against each factor's default are labelled **exploratory (n = 5 per level)** with Holm applied within a factor.
- **Small-sample honesty:** with 10 versus 10 the test has limited power, and 5 versus 5 even less; `analysis_report.md` states `n` beside every p-value and avoids "significant" wording for exploratory comparisons.
- **E9:** paired Wilcoxon signed-rank on `moved_count` and on `delta_soft` (repair vs warm re-solve) across the 20 scenarios, with the note that the re-solve has no perturbation term.

### 7.2 Curves and time-to-X (`curves.py`)

- **History alignment:** each run's history is a step function (best cost carries forward). `align(histories, x_axis, grid)` resamples every run on a common grid (evaluations or seconds) by carrying the last row at or before each grid point; before the first row the value is the first row's value. `aggregate(...)` returns the per-grid median, min and max across seeds.
- **Best known:** per `(dataset_id, scale, budget_mode)`, the minimum `soft_total` over all **feasible** headline runs (E1, and E4 for its scales), both algorithms, all seeds.
- **`time_to_5pct`:** the first history row with `best_hv == 0` and `best_soft <= 1.05 * best_known`; `NaN` (censored, counted) if none. The evaluation-based twin uses the `evaluations` column.
- **First feasible** comes from `SolveResult` (`time_to_first_feasible_s`, `evals_to_first_feasible`); censored runs are counted, never imputed.

### 7.3 Pareto helper

`pareto_front(points, minimize=(True, True))` returns the non-dominated indices of `(student_score, teacher_score)` and of `(S1, S6)`; used only to flag and draw the front in F7 (no extra runs).

---

## 8. Outputs, CLI & Integrity

### 8.1 Tables (`tables.py`; each saved as `.csv`, `.md`, `.tex`)

| ID | Experiment | Content |
| :--- | :--- | :--- |
| T0 | all | datasets (counts, events, fingerprints), budgets, seeds, hardware and calibration (reproducibility table) |
| T1 | E1 | per algorithm and budget mode: feasibility rate, HV mean and max, soft total mean ± SD, median, min, max (feasible runs, `n` shown), per-term normalised and weighted means S1–S11, runtime, evaluations, evaluations per second |
| T2 | E3 | time and evaluations to first feasible and to within 5% of best known (median, IQR, censored counts), fixed-budget final cost, serial timing check |
| T3 | E4 | per scale: events, runtime mean ± SD, time per evaluation (ms), final cost, feasibility rate, time to first feasible; log-log growth exponent per algorithm (**3 points only**, stated), Holm-adjusted tests per scale |
| T4 | E5 | per factor and level: median and range of final cost, feasibility rate, difference from the default, exploratory Holm-adjusted p (n = 5) |
| T5 | E6 | mean ± SD, median, min, max, feasibility rate, U, p, Holm-adjusted p, Cliff's delta (+ label), bootstrap CI of the median difference, per budget mode |
| T6 | E7 | counts of violated constraint types over all runs and over stress runs; for infeasible runs the top conflicting events with features and the diagnosis category |
| T7 | E8 | each weight configuration: weights, mean `student_score`, `teacher_score`, S1, S6, feasibility rate, Pareto flag |
| T8 | E9 | per scenario and strategy rows; summary (median and IQR of moves, `moved_fraction`, `delta_soft`, runtime; success rate; level distribution; paired tests) |
| T9 | fairness | for feasible E1 runs: per algorithm x rank and x employment: mean per-teacher penalty, Gini, max/mean ratio (rank is **not** an optimiser input; the table says so) |

Every table has a caption from `style.caption(...)` containing dataset, seeds, budget, `n`, and the solver commit (written to `captions.md`).

### 8.2 Figures (`figures.py`; matplotlib PNG at **300 dpi** plus Plotly JSON for the GUI)

| ID | Experiment | Content |
| :--- | :--- | :--- |
| F1 | E2 | convergence: median line with min–max band over the 10 seeds, GA and SA on common axes; panels for evaluations and seconds; a log-y variant and a soft-only-after-feasibility variant; markers at the median first-feasible point |
| F2 | E3 | bars with bootstrap 95% CIs: time to first feasible, to within 5%, final cost at the fixed budget |
| F3 | E4 | three panels vs events: runtime (log-log), final cost, feasibility rate; per-seed points visible |
| F4 | E5 | box plots of final cost per level, one panel per algorithm and factor |
| F5 | E6 | box plots GA vs SA (both budget modes) annotated with the Holm-adjusted p and Cliff's delta |
| F6 | E7 | stacked bars of violated constraint types and diagnosis counts (stress runs) |
| F7 | E8 | scatter `student_score` vs `teacher_score` with the Pareto front; second panel S1 vs S6 |
| F8 | E9 | strip/histogram of moves (repair vs warm vs cold), runtime bars, delta-soft distribution |
| F9 | fairness | per-group penalty box plots by rank and employment, GA vs SA |

Style rules (tested): labelled axes with units, title, legend; **colours only from `style.py`** (no hex literals in `figures.py`); the same GA/SA colours in every figure and in the GUI; colour-blind-safe palette with marker or linestyle differences so figures survive greyscale printing; every figure function returns gracefully (an annotated empty figure) when its data is missing.

### 8.3 Summary (`summary.py`)

- `numbers.json` / `numbers.md`: every headline number cited in the report (feasibility rates, medians, p-values, effect sizes, growth exponents, repair medians) in one place, each with its source table and `n`; the report copies numbers from here.
- `analysis_report.md`: an auto-generated draft with the main findings stated cautiously (`n`, caveats, which comparisons are exploratory), the list of censored or excluded runs, the mixed-code-hash warning if any, and the standing caveats (equal wall-clock vs equal evaluations, SA vs GA cost model, single synthetic dataset). It is a drafting aid, **not** conclusions.

### 8.4 CLI

```text
python -m timetabler.experiments run --suite {all,core,e1,...,e9} [--workers N] [--budget-s 60]
        [--eval-budget 30000] [--seeds 0-9] [--results-dir results] [--force] [--retry-failed]
        [--allow-dirty] [--smoke] [--dry-run] [--no-analyze]
python -m timetabler.experiments analyze [--results-dir results] [--skip-verify]
python -m timetabler.experiments status
python -m timetabler.experiments preflight
python -m timetabler.experiments verify-results [--results-dir results]
python -m timetabler.experiments replay --n 3 [--results-dir results]
python -m timetabler.experiments report-pack [--out results/report]
```

- `run --suite all` runs every stage and then `analyze` (unless `--no-analyze`); `core` = E1–E4 and E6 shared runs; `--dry-run` prints the plan (run counts per experiment and an estimated duration) without executing.
- `--smoke` swaps in tiny budgets (3 s), seeds 0–1, `scaled_50` only and `results_smoke/` as the output directory, so the whole pipeline can be exercised in a few minutes (used by the pipeline test and as a pre-flight rehearsal).
- `analyze` first runs `verify-results` (skippable) and builds only what the available data supports, listing missing experiments in `analysis_report.md`.

### 8.5 Integrity tools (`integrity.py`)

- **`preflight`:** prints and saves clean-tree status, commit, solver-code hash, dataset fingerprints, the `TimetableConfig` flags and weights that will be used, the repair penalty scale, the planned run counts and estimated duration, machine calibration, and a checklist ("advisor decisions logged in `docs/decisions.md`", "no other heavy processes running").
- **`verify-results`:** for **every** record: reload the placements, rebuild the problem from the stored dataset id and weights, re-run the independent `verify`, recompute the cost from scratch, and compare with the stored metrics (HV and costs within `1e-9`; a mismatch is an error). Records with a different `dataset_fingerprint` than the manifest are flagged. Exit code non-zero on any mismatch.
- **`replay`:** pick `n` deterministic (`evals`-mode) runs, re-run them from their stored params and seeds, and require **bit-identical placements and history** (excluding `elapsed_s`). Time-mode runs are documented as non-reproducible bit-for-bit and are checked only by `verify-results`.
- **`report-pack`:** copies figures, tables, captions, `numbers.*`, the manifest and the analysis report to `results/report/` for the report appendix; optionally `results/runs_archive.zip` (decision X9).

---

## 9. Compute Budget (estimates from Specs 2–5 measurements; to be refreshed by `--dry-run`)

| Block | Runs | Approx. time (sequential) |
| :--- | :--- | :--- |
| E1 time mode | 20 x 60 s | 20 min |
| E1 evals mode (30,000) | 10 GA x ~60 s + 10 SA x ~25 s | 15 min |
| E3 serial timing check | 6 x 60 s | 6 min |
| E4 evals mode (`scaled_50`, `scaled_150`) | 40 runs, 20–100 s each | 40 min |
| E5 sensitivity (30 s) | 100 | 50 min |
| E7 stress | 40 x 5–10 s | 5 min |
| E8 trade-off (30 s) | 36 | 18 min |
| E9 | 1 baseline + 20 tasks (repair about 1 s, two re-solves about 16 s each) | 12 min |
| **Total** | about 270 runs | **about 2.7 h sequential, about 45–70 min with 4 workers** |

With `workers` below the physical core count the headline wall-clock numbers stay trustworthy; the calibration step reports the slowdown actually seen.

---

## 10. Design Rationale (for the report and the viva)

| Decision | Why |
| :--- | :--- |
| Time mode is the headline, evals mode secondary | One SA evaluation is about 10x cheaper than one GA full evaluation, so equal evaluations hides a large practical difference; both views are shown |
| Fresh process per run (`spawn`, one task per child) | No hidden state, scheduling-order independence, a crash only loses one run |
| Parent is the single writer of `results.csv` | No file races; resume logic stays trivial |
| Experiments disable early stopping | Both algorithms consume the full budget, so runtime and quality are compared at equal effort |
| Final cost compared with the hard penalty included | Infeasible runs are penalised, not silently dropped (survivorship bias); soft cost among feasible runs is a labelled second view |
| Rank-based tests plus effect sizes and CIs | Costs are skewed and n is small; p alone is not the story |
| Stress runs for E7 | Base runs are all feasible, so error analysis would otherwise have nothing to analyse |
| Normalised student/teacher scores for E8 | Weighted costs are not comparable across different weight vectors |
| Code freeze, commit and solver-code hash in every run | The PRD rule; makes the results attributable to one version of the code |
| scipy confined to `stats.py` | PRD allows scipy for tests only; confinement is checkable by a static test |

---

## 11. Decisions Made in This Spec (reversible; log in `docs/decisions.md`)

| # | Decision | Default | Why / how to change |
| :--- | :--- | :--- | :--- |
| X1 | Budgets | time 60 s (headline), 30 s for sweeps; evaluations 30,000; `resolve_evals` 20,000 | PRD §6.4 range; CLI flags |
| X2 | Seeds | 0–9 (E1, E3, E4, E6, E7), 0–4 (E5), 0–2 (E8), 0–19 (E9 scenarios) | Published in `suites.py` and T0 |
| X3 | Early stopping disabled in experiments | GA stagnation 100000, SA `stagnation_steps=None` | Equal effort for both algorithms |
| X4 | Process model | `spawn`, `max_tasks_per_child=1`, `workers = cpu_count // 2` | Isolation and reproducibility |
| X5 | E5 T_0 sensitivity via `t0_accept` {0.3, 0.8, 0.95}; SA alpha sweep in geometric mode | n/a | `t0` absolute is calibration-dependent; alpha only matters in geometric mode (documented) |
| X6 | Student and teacher scores | normalised S1+S2+S5+S7 and S3+S6, equal weights | Comparable across weight configurations |
| X7 | Statistics | Mann–Whitney (primary), Cliff's delta, bootstrap CI (10,000, seeded), Holm, Wilcoxon (E9) | PRD E6 asks for Mann–Whitney or Wilcoxon |
| X8 | E7 stress configurations | `base` at 5 s and `scaled_150` at 10 s | Chosen so that infeasible runs occur; flagged `stress=True`, excluded from E1/E6 tables |
| X9 | What is committed | summaries (`results.csv`, `repair_results.csv`, `tables/`, `figures/`, captions, manifest, numbers); `results/runs/` is archived to `runs_archive.zip` for submission if larger than about 25 MB | Keeps the repository light; the numbers stay attributable |
| X10 | `evals` mode safety cap | 300 s wall-clock | Prevents a stuck run; a firing cap is reported and excluded from deterministic claims |

---

## 12. Tests

Fast tests run in the default suite with synthetic data and stubbed solvers; the pipeline test is `@pytest.mark.slow`.

### 12.1 Statistics, curves and diagnosis (`tests/test_experiments_stats.py`)

1. **`summarize`:** known inputs give exact mean, SD (`ddof=1`), median, quartiles, min, max.
2. **Mann–Whitney:** a small hand-checkable example matches `scipy.stats.mannwhitneyu` called directly; identical samples give `p = 1`; `cliffs_delta` is `1` for fully separated samples, `0` for identical, antisymmetric under swapping; `delta_magnitude` thresholds are exact.
3. **Bootstrap CI:** reproducible for a fixed seed; for synthetic samples with a known median shift the interval contains the true shift in at least 90% of 200 repetitions; the interval of identical samples contains 0.
4. **Holm:** the textbook example gives the textbook adjusted values; adjusted values are monotone and capped at 1.
5. **Wilcoxon signed-rank:** zero differences are handled and `n_eff` is reported; fully tied inputs do not raise.
6. **History alignment:** a synthetic step history aligns exactly (carry-forward, value before the first row equals the first row); min, median, max aggregation over three synthetic runs is hand-checked; both axes (evaluations, seconds) work.
7. **Time-to-X:** `time_to_5pct` on a synthetic history equals the hand-computed row; a run that never reaches 5% of best known is `NaN` and counted as censored; best-known uses feasible runs only.
8. **Pareto:** hand-built points give the expected non-dominated set; ties and duplicates are handled.
9. **Diagnosis:** crafted event features map to the expected categories in the documented rule order (shared elective first, then lab bottleneck, tight teacher availability, room scarcity, other); the thresholds are the module constants.

### 12.2 Suite definitions (`tests/test_experiments_suites.py`)

10. **Counts:** E1 = 40 runs, E4 = 40 new runs, E5 = 100, E7 = 40, E8 = 36, E9 = 1 baseline + 20 scenario tasks, total about 270; seeds exactly as published; `run_id`s unique and deterministic.
11. **Parameters resolve:** every `RunSpec`'s merged parameter dict passes the right solver's `resolve_params` (typos in experiment definitions cannot slip through).
12. **Fair-comparison invariants:** every GA run has an SA twin in E1, E4 and E7 with identical dataset, seed, weights, budget mode and budget value; time-mode GA has `generations=100000` and no evaluation cap; time-mode SA has `max_evaluations=None`; stagnation disabled everywhere; the only parameters that differ between twins are the algorithm's own.
13. **E5 levels:** each factor's levels match §4.3, including the default level; the default config exists at the 30 s budget.
14. **Stages and ids:** E9 scenario tasks are stage 1, the E3 serial timing check (6 runs, `config_key` starting `timing-serial`) is stage 2 and executes with one worker, every other task is stage 0; every `run_id` in the full suite is unique (GA and SA twins differ by the algorithm segment; time and evals modes and scales differ by `config_key`).

### 12.3 Runner (`tests/test_experiments_runner.py`; solvers stubbed with a fast fake)

15. **Resume:** a second `run_suite` call skips completed tasks; `--force` reruns; a truncated last CSV line is tolerated and its run is repeated.
16. **Single writer:** the parent appends rows in completion order; the file is valid CSV after an interrupted run (simulated).
17. **Failures:** a stub raising in some tasks produces `failures.csv` entries, the other tasks complete, the summary reports the counts, the exit code is non-zero; `--retry-failed` reruns exactly those.
18. **Freeze guard:** a dirty tree (monkeypatched) refuses to start without `--allow-dirty`; the manifest and every record contain the commit and `solver_code_hash`; mixed hashes produce a warning in `analyze`.
19. **Isolation:** each task runs in its own process (distinct PIDs recorded by the stub) and a module-level mutation in one task is not visible in another.
20. **`--dry-run` and `--smoke`:** the dry run prints per-experiment counts and executes nothing; smoke mode uses `results_smoke/`, tiny budgets and 2 seeds.
21. **Machine calibration:** returns serial and parallel evaluations per second and a ratio; the warning triggers below 0.8 (with the numbers injected).

### 12.4 Outputs (`tests/test_experiments_outputs.py`)

22. **Schema:** `results.csv` header equals §6.1 exactly; `repair_results.csv` equals §6.2; derived columns (`time_to_5pct_s`) are filled from histories; `soft_total + hard_penalty == total_cost` for every synthetic row.
23. **Tables:** each of T0–T9 builds from synthetic results, writes `.csv`, `.md` and `.tex`, and the CSV round-trips; captions contain dataset, seeds, budget, `n` and commit.
24. **Figures:** each of F1–F9 builds from synthetic results, writes a PNG at 300 dpi (checked via image metadata or size) and a Plotly JSON that loads; empty data produces an annotated empty figure without raising.
25. **Style:** `figures.py` and `tables.py` contain no hex colour literals; GA and SA colours come from `style.py` and equal the GUI's constants (`app/config.py`); lines also differ by linestyle or marker.
26. **Summary:** `numbers.json` contains every headline number with source and `n`; `analysis_report.md` lists censored runs and the standing caveats; exploratory comparisons never use the word "significant".
27. **scipy confinement:** an AST test passes only if `scipy` is imported in `analysis/stats.py` and nowhere else; forbidden solver libraries remain absent.
28. **No global randomness:** `test_no_global_random.py` roots extended to `timetabler/experiments/` (bootstrap and shuffling use explicit generators).

### 12.5 Integrity and pipeline (`tests/test_experiments_pipeline.py`, `@slow`)

29. **`--smoke` end to end:** the full pipeline (plan, run, results, `verify-results`, `analyze`, `report-pack`) completes in the smoke configuration; all T/F files exist; the GUI Analytics loader reads the smoke `results.csv`.
30. **`verify-results`:** passes on the smoke output; after altering one stored placement (or one stored cost) it reports the exact run and exits non-zero.
31. **`replay`:** re-running two deterministic smoke runs reproduces placements and history bit-for-bit (excluding `elapsed_s`).
32. **Determinism of the plan:** two `--dry-run` invocations produce identical task lists and orders.

---

## 13. Acceptance Criteria

1. `python -m timetabler.experiments run --suite all` on a clean, frozen checkout produces `results/` with `results.csv`, `repair_results.csv`, tables T0–T9, figures F1–F9, `captions.md`, `numbers.json`, `analysis_report.md` and `manifest.json`, with **no manual steps**; the README documents this one command.
2. **Completeness:** E1–E9 produce the outputs in §4.3 with the published seeds; failed or censored runs are listed, never hidden; if any run failed the pipeline exits non-zero and says which.
3. **Fair comparison:** the invariants of test 12 hold for the full suite; both budget modes are reported for E1; evaluations per second appear beside every GA/SA comparison.
4. **Integrity:** `verify-results` passes on the final `results/` (zero mismatches); `replay --n 3` reproduces three deterministic runs bit-for-bit; every record carries the commit and `solver_code_hash`, and the final `results/` contains exactly one hash.
5. **Statistics:** E6 reports mean ± SD, median, min, max, feasibility rate, Mann–Whitney U with two-sided p and Holm adjustment, Cliff's delta and the bootstrap CI, for both budget modes, with `n` shown; exploratory comparisons are labelled as such.
6. **Figures and tables:** all generated from the data files only (a CI test regenerates them from `results.csv` alone), 300 dpi PNG plus CSV/Markdown/LaTeX, consistent GA/SA colours shared with the GUI, captions with dataset, seeds, budget.
7. **E7 has substance:** the stress runs produce at least some infeasible runs (if not, tighten the stress configuration and record the change), and each infeasible run has a diagnosis; otherwise the report must say that no infeasible runs occurred and why.
8. **E9:** 20 scenarios (10 teacher, 10 room) with paired comparison of repair vs warm and cold re-solve on moves, delta soft cost, runtime and success rate; the baseline timetable is stored and referenced by id.
9. **Fairness (Task 5):** T9 and F9 exist for feasible E1 runs with Gini and max/mean ratios by rank and employment, and state that rank is not an optimiser input.
10. **Compute:** `--dry-run` prints the estimated duration; the full pass completes within the Week 3 window (target under about 90 min with 4 workers); calibration results are in the manifest.
11. `pytest` passes the full suite (Specs 1–6 plus the new test files; the slow pipeline test may be excluded with `-m "not slow"`).
12. Every public function in `timetabler/experiments/` has a docstring explaining **why** the design choice was made (viva readiness).

---

## 14. Suggested Implementation Order

1. Additions of §3 (`save_run(run_id=...)`, shared palette in `style.py`, dependency pins, scipy confinement test, early-stop switch check).
2. `analysis/stats.py`, `curves.py`, Pareto helper and `diagnosis.py` with tests 1–9 (pure code, no solvers needed).
3. `suites.py` with tests 10–14 (this fixes the experimental design on paper before any compute).
4. `results.py` (schemas, append, load, resume) and `manifest.py`; tests 15–16, 18, 22.
5. `worker.py` and `runner.py` with a stub solver; tests 15–21; then wire the real solvers.
6. `tables.py`, `figures.py`, `summary.py` on synthetic data; tests 23–28.
7. `integrity.py` (`verify-results`, `replay`, `preflight`) and the CLI; tests 29–32 with the `--smoke` configuration.
8. **Rehearsal:** run `--smoke` end to end, read every output, fix the pipeline; run `--dry-run` for the real suite and check the estimate.
9. After the advisor meeting and the code freeze: `preflight`, then `run --suite all`, then `verify-results`, `replay`, `report-pack`; update `README.md`, `CONTEXT.md` §8 and `docs/decisions.md` with the final numbers and decisions X1–X10.

---

## 15. Handoff Notes

- **Report:** copy numbers only from `numbers.json`; figures and tables from `results/report/`; cite the commit and manifest. State plainly that (a) SA's advantage is largely cost-model driven (equal wall-clock vs equal evaluations), (b) results come from one synthetic dataset and 10 seeds, (c) the E5 comparisons are exploratory, (d) rank was never an optimiser input.
- **GUI (Spec 6):** the Analytics "Experiments" tab reads `results/results.csv`, `repair_results.csv` and the figure JSON files; all of them are small and committed so the hosted app shows the final figures.
- **Demo video:** the five-minute script uses the GUI only; show one headline figure (F1 or F5) from the Analytics tab and quote its caption.
- **Submission:** include `results/` summaries in the repository, `runs_archive.zip` in the submission bundle, the manifest, and the exact command line used (stored in the manifest).

---

## 16. Known Risks

| Risk | Why it matters | Mitigation in this spec |
| :--- | :--- | :--- |
| Wall-clock results depend on machine load | Parallel runs are slower than serial; the headline comparison could be questioned | Worker cap, machine calibration, serial timing check (E3), evaluations per second reported, `evals` mode as a deterministic secondary view |
| Both algorithms are 10/10 feasible on base | E7 would have no infeasible runs to analyse; E6 differences may be small | Stress runs with tighter budgets and `scaled_150`; soft cost among feasible runs as a second comparison; feasibility rate reported at every scale |
| Small samples (10 and 5 seeds) | Low power, unstable p-values | Effect sizes and bootstrap CIs, Holm correction, `n` beside every p, exploratory labels |
| SA's advantage is partly structural | Readers may read it as "SA is better" | The report text rule above; evaluations per second and timing splits shown; both budget modes |
| Parameter sweeps interact with the budget | SA geometric alpha runs end hot; GA population 200 gets few generations in 30 s | Report `final_temperature` and generations reached; interpretation per factor must mention the budget |
| Code changes between partial runs | Mixed results from different solver versions | Freeze rule, dirty-tree refusal, `solver_code_hash` per run, mixed-hash warning in `analyze` |
| Silent bad rows | A wrong cost in `results.csv` poisons every figure | From-scratch metrics, `verify-results` gate in `analyze`, tampering test |
| Long runtime of the full pass | Late discovery of a pipeline bug costs hours | `--smoke` rehearsal, `--dry-run` estimate, resumable runner, one run per process |
| Advisor rules change after the pass | Everything must be rerun | Pre-run condition in §3 and the `preflight` checklist; the runner is resumable but `--force` is needed to rerun on changed config (fingerprint mismatch is flagged) |
