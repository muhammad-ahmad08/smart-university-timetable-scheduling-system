# Decisions log — Specs 3–4 (GA, SA + shared solver infrastructure)

This file records decisions and measured results for Specs 3 and 4, approved
deviations from the written specs, and the profiling numbers required by their
acceptance criteria. It complements `CONTEXT.md` (frozen interfaces) and the
individual spec documents.

---

## Final assumptions (no advisor meeting held)

**Date: 2026-12-11.** No advisor meeting could be held, so the following are our
own assumptions for the experiment pass, not advisor decisions. They are now
final for that pass.

- **ASSUMPTION D1 — no reserved blocks.** `reserved_blocks` is empty in
  `data/base`, `data/scaled_50` and `data/scaled_150`, so no CSP hours exist in
  the dataset and **S9 is constant 0**.
- **ASSUMPTION D2 — Friday break is soft.** `friday_break_is_hard` is `False`
  and `friday_break_slots` is `[27]`: S8 (weight 20) discourages classes in
  Friday slot 27 but still allows them. A hard break was considered and
  rejected because it would raise lecture-room utilisation from about 94% to
  about 97% and invalidate the earlier feasibility measurements.
- **ASSUMPTION — repair perturbation scale.** A day change (3) is worse than a
  same-day slot change (2), which is worse than a room-only change (1), with
  `+(sections - 1)` for shared events and `lambda_perturbation = 20`.
- **X1–X10 are final for the experiment pass** (they are no longer
  provisional); the X8 stress calibration in §13.2 still applies.

These results hold only under these assumptions. Changing any of these rules
(for example making the Friday break hard or adding reserved blocks) requires
regenerating `data/` and re-running the experiments.

---

## 1. Scope

Spec 3 delivers:

- additive Spec 2 helpers (`current_cost`, `separable_soft_raw`,
  `Solution.from_placements`, shared cache matching and occupancy adjustment);
- `timetabler/solvers/common.py` — `ProgressEvent`, `SolveResult`, `StopReason`,
  `EvalCounter`, `Budget`, `make_streams`, `history_sample`, `SolverContext`,
  `build_context`, `LightOccupancy`, `vector_clash_counts`,
  `conflict_event_indices`;
- `timetabler/solvers/constructive.py` — greedy/randomised-greedy construction
  and initial-population assembly;
- `timetabler/solvers/ga_operators.py` — selection, elitism, crossover,
  mutation, bounded repair, diversity;
- `timetabler/solvers/ga.py` — parameter resolution, the generation loop, stop
  reasons, result assembly and the frozen `solve` / `solve_from` API;
- `tests/test_solvers.py`, extended static guards and `pytest.ini` markers;
- `scripts/profile_ga.py` (manual profiling, intentionally not a pytest test).

---

## 2. Additive Spec 2 changes

These are additive; no existing Spec 2 public behaviour changed.

### 2.1 `current_cost(problem, solution) -> (total, hard_violations)`

GA and repair move a solution in place and need its cost immediately. Rebuilding
the full objective would dominate a generation. `current_cost` reads the cached
`CostBreakdown` in O(1) and falls back to `evaluate` only when the cache is
missing or stale (checked with `cache_matches`). It therefore always agrees with
`evaluate(...).total/.hard_violations`; this is tested on base.

### 2.2 `separable_soft_raw(problem, event_idx, placement)`

S3, S7, S8, S9 and S11 depend on exactly one event and its placement. The scalar
helper is now the single implementation used by `evaluate_soft`-equivalent paths
and by the delta evaluator; `delta.py`'s former private `_event_terms` was
removed. A test sums the helper over all events on 200 random base solutions and
compares with `evaluate`'s raw values (max observed S11 floating error 1.8e-13,
well inside 1e-9).

### 2.3 `Solution.from_placements` and `cache_matches`

- `Solution.from_placements(placements)` converts a list/tuple/numpy row into a
  `Solution` with `_cache=None`; solver code never hand-constructs `Solution`
  with a stale cache.
- `cache_matches(problem, solution, cache)` centralises the three-part cache
  validity check (identity of placements, `id(problem)`, current weights). Both
  `delta` and `current_cost` use it, so "stale cache" cannot be defined two
  different ways.

### 2.4 `adjust_event_occupancy`

The teacher/section/room cell update used by the delta evaluator was moved into
`model/solution.py` and exported. The delta evaluator and
`apply_move_inplace` now share it, which is what keeps their occupancy tables
bit-identical.

### 2.5 Reference implementations retained for tests

- `constraints/moves.py::_conflict_events_reference` — the original O(n²)
  pairwise conflict scan.
- `model/solution.py::_apply_move_inplace_reference` — the original full-rebuild
  path for in-place moves.

Both are private and only used by tests as oracles. They are not part of the
solver API.

---

## 3. Approved deviations

### D1 — conflict extraction from occupancy tables

**Decision.** `conflict_events` (Spec 2, public) is now derived from the
occupancy cache in O(events × duration). The original pairwise scan is kept as
`_conflict_events_reference`.

**Why.** The old implementation took ~41 ms per call on `data/base` because it
did `combinations(255, 2)` three times. Repair calls conflict extraction on
every step, so the old version would have made bounded repair unusable. The new
version takes ~0.75 ms warm (including cache validation) and returns identical
event indices, including H10 rule violations.

**Tests.** `_conflict_events_reference` is compared with the fast version on 20
random base solutions and the near-feasible fixture in
`tests/test_constraints.py`. `timetabler/solvers/common.py::conflict_event_indices`
calls the same shared `conflict_indices_from_occupancy` scan with the solver's
`LightOccupancy` tables, so Spec 4 (SA) can reuse it without building a
`Solution` cache; the solver-local wrapper is compared with the O(n²) oracle on
50 random solutions and the near-feasible fixture in `tests/test_solvers.py`.

**H10 fallback.** Custom H10 rules cannot be inferred from occupancy. Both
`conflict_events` and `conflict_event_indices` fold in rule violations (the
public function directly; the solver-local one delegates to `conflict_events`
when `ctx.has_h10_rules`). Repair additionally checks `delta_total` before
accepting a move in H10 mode, so the "HV never increases" guarantee holds even
when the vectorised score cannot see a custom rule.

### D2 — incremental cache update in `apply_move_inplace`

**Decision.** `apply_move_inplace` updates every cache field incrementally:

- the three occupancy tables by subtracting the old cells and adding the new
  ones (`adjust_event_occupancy`);
- the signature from the resulting placements;
- the cached `CostBreakdown`, including its per-teacher and per-section tables,
  from the incremental delta evaluator.

The previous full-rebuild implementation is kept as
`_apply_move_inplace_reference`.

**Why.** The old path rebuilt all occupancy tables and then called `delta`; it
measured ~1.43 ms per move on base. The incremental path measures ~0.74–0.90 ms.
Mutation applies several moves per child and repair applies up to 20, so this is
a direct generation-time saving.

**Equality guarantee.** A test applies 100 moves of every kind from both a
random and a near-feasible solution to two clones, once through the incremental
path and once through the reference path, and compares every cache field:
three occupancy arrays, signature, problem key and every `CostBreakdown` field
(hard violations, hard-by-type, raw/normalised/weighted soft terms, total,
per-teacher and per-section). Each fast-path result is also compared with a
fresh `build_cache` + `evaluate`. The existing 5,000-move chained test
(including undo steps) now performs the same full-field check at every 500-move
checkpoint.

---

## 4. Solver architecture

### 4.1 `build_context`

`SolverContext` stores per-event int32 domain arrays (`dom_start`, `dom_room`),
per-event duration offsets, and `dom_static` — the weighted S3/S7/S8/S9/S11 cost
of every placement. `dom_static` is computed vectorised (the scalar helper would
be called tens of thousands of times per construction) and is cross-checked
against `separable_soft_raw` weighted/normalised for every placement of every
event on base.

`build_context` takes ~49–76 ms on base (machine-dependent). It is built once
per `solve`; the context is passed explicitly to operators, never cached at
module level keyed on `id(problem)`.

### 4.2 Constructive seeding

- Events are ordered by `most_constrained_order` with optional stable jitter.
- For each event, every placement is scored with
  `W_H * vector_clash_counts + dom_static`, and the choice is drawn from the
  best `rcl_size` distinct scores.
- `greedy_solution` is RCL 1 with no jitter and is seed-independent.
- `rcl_size=1, order_noise=0` is tested to equal `greedy_solution`.
- `initial_population` uses `ceil(constructive_fraction * size)` constructive
  individuals, cycling RCL sizes `{2, 3, 4}` and order noise `{0.05, 0.1, 0.2}`;
  the rest are `random_solution`. Per-individual seeds come from the `"init"`
  stream only.
- `solve_from` uses warm-start solutions first, pads with fresh individuals and
  truncates at `population`.

Measured on base: greedy ~20–22 ms; randomised constructive ~38–42 ms per
individual; constructive mean HV ~18–20 vs random ~250.

### 4.3 Selection and elitism

- Tournament selection returns the minimum-cost of `k` uniform contestants;
  ties resolve to the lower index. Roulette uses fitness `1/(1+cost)`, which
  applies little pressure within one HV level and strong pressure across levels
  (documented in the operator docstring).
- `elite_indices` is a stable argsort, so ties resolve by lower index.
- `copy_elites` copies placements and shares the already-built cache. Elites are
  never mutated in place (only children are), so sharing is safe and avoids a
  deep copy of the per-entity breakdown each generation.
- `elite_count = ceil(elite_frac * population)`; `elite_frac=0` disables elitism
  while best-so-far is still tracked.

### 4.4 Crossover

- With probability `1 - p_c`, children are clones of the parents.
- Otherwise, `crossover_mix` selects section-block or uniform.
- Section-block exchanges every event that touches at least one chosen section;
  a shared elective follows the "any section in S" rule. A non-empty proper
  subset of sections is drawn; if the dataset has fewer than two sections the
  fallback is uniform.
- Every child gene is therefore in-domain and equals one parent's gene for that
  event (tested).

### 4.5 Mutation

- Each gene is selected with probability `p_m`; a kind is drawn from
  `mutation_mix` (`relocate 0.40, room 0.15, day 0.15, swap 0.20, lab_swap 0.10`).
- Legality is delegated to Spec 2's `sample_legal_move`; the operator never
  duplicates domain rules.
- If a kind returns no legal move, `relocate` is tried; if that also fails the
  gene is counted in `mutation_failed`.
- Every applied move counts one delta evaluation and updates the solver's
  `LightOccupancy` plus the solution cache.
- When adaptive mutation is enabled and the previous generation's diversity is
  below `diversity_threshold`, `p_m_eff = min(3 * p_m, 0.2)` for that
  generation.

### 4.6 Bounded repair

- Only conflicted events are considered, chosen uniformly from
  `conflict_event_indices`.
- Candidates are scored by `W_H * clash_count + dom_static`, excluding the
  event's own contribution at its current cells.
- The current placement is always in the candidate set, so the chosen key is
  never worse than staying put. `dom_static` is bounded by the sum of soft
  weights (~42) while `W_H = 1000`, so a lower key cannot hide an extra hard
  violation; this is the proof behind "HV never increases". The H10 fallback
  additionally checks `delta_total`.
- At most `repair_steps` events are examined; failing to reach HV 0 keeps the
  partial improvement (Lamarckian, penalty fallback).

Measured on base: ~36–46 ms per repaired child (20 steps).

### 4.7 Diversity

Mean normalised pairwise Hamming distance over genes, computed from per-gene
allele counts:

`d = mean_g (n² − Σ_a c_{g,a}²) / (n(n−1))`

This is O(population × events) instead of O(population² × events) and is tested
against brute-force pairwise Hamming on small populations.

### 4.8 Evaluation counting

- One full evaluation = one cache build / `evaluate` / cold `current_cost`.
- One delta evaluation = one `delta_total` call or one applied in-place move
  whose updated cost is used.
- `EvalCounter.total = full + delta`; `SolveResult` reports all three.
- `Budget.exhausted()` checks `max_evaluations` first (deterministic) and then
  the wall-clock deadline. The driver checks after every counted evaluation,
  including during construction, mutation and repair, so
  `max_evaluations = N` stops with exactly `N`.

### 4.9 History, callback, determinism

- GA history columns are exactly the Spec 3 columns:
  `generation, evaluations, elapsed_s, best_cost, mean_cost, worst_cost,
  best_hv, best_soft, diversity, feasible_count`.
- Generation 0 is logged after the initial population is evaluated.
- `history_sample` keeps the first row, last row and the first feasible row,
  plus an evenly spaced subset, capped at 2000 rows.
- Callbacks fire at generation 0 and every `callback_every` generations. Only
  `False` stops the run; `None` continues; exceptions propagate.
- Stop reasons: `max_generations`, `time_budget`, `max_evaluations`,
  `stagnation`, `callback_stop`.
- A run stopped by `time_budget` is flagged `deterministic=False`;
  `evals_to_first_feasible` is the reproducible twin of
  `time_to_first_feasible_s`.

**Interpretation note (timing vs determinism).** `elapsed_s` is a fixed history
column and is inherently wall-clock dependent. “Identical history” in the
determinism test therefore compares every search-state column and excludes only
`elapsed_s`. This keeps the CSV useful for Spec 7 runtime plots while preserving
bit-for-bit reproducibility of placements, costs, diversity, feasibility counts
and evaluation counts. Timing never feeds a search decision.

### 4.10 Result assembly

`SolveResult` carries:

- `best_solution`, recomputed `best_cost` (fresh `evaluate`) and a fresh
  `verification`;
- `feasible == verification.is_feasible`;
- history, runtime, seed, resolved params;
- full/delta/total evaluations, stop reason, first-feasible time/evaluations,
  determinism flag;
- `extra`: init statistics, operator statistics, per-phase timing, final
  population statistics, effective `p_m`, warm-start count.

If `evaluate(...).hard_violations != verification.hard_violations` for the final
domain-legal solution, the solver raises `AssertionError`. `to_dict()` contains
no placements.

---

## 5. Spec 3 parameter decisions (A1–A5)

| # | Decision | Value | Notes |
| :--- | :--- | :--- | :--- |
| A1 | Fraction of children repaired | `repair_fraction = 0.5` (profile-driven; see §7.4) | `0` disables repair |
| A2 | Mutation weights | `0.40 / 0.15 / 0.15 / 0.20 / 0.10` | relocate / room / day / swap / lab_swap |
| A3 | Crossover split | `crossover_mix = 0.5` | equal section-block/uniform probability |
| A4 | Warm start | `solve_from(..., initial_population=...)` keyword-only | keeps `solve` frozen |
| A5 | Equal-budget mode | `max_evaluations` primary; wall-clock secondary | deterministic vs flagged |

---

## 6. Microbenchmarks (pre-profiling, this machine)

These are single-call means on `data/base`; they explain the optimization
decisions and are not CI assertions.

| Operation | Before | After |
| :--- | ---: | ---: |
| `evaluate` | ~5.8–7.5 ms | unchanged |
| `delta_total` | ~0.48–0.58 ms | unchanged |
| `apply_move_inplace` | ~1.43–1.56 ms | ~0.74–0.90 ms |
| `conflict_events` | ~41 ms | ~0.75 ms |
| `build_context` | — | ~49–76 ms |
| `vector_clash_counts` | — | ~0.07 ms/event |
| constructive build | — | ~38–42 ms |
| repair (20 steps) | — | ~36–46 ms/child |

---

## 7. Profiling report — `data/base`, 60 s

Produced by `python scripts/profile_ga.py --time-budget 60`
(raw output: `profiling/ga_profile.txt`, JSON: `profiling/ga_profile.json`).
Machine and load affect absolute numbers; the decisions below use relative
comparisons and feasibility counts.

### 7.1 Constructive seeding and generation 0

Measured with population 50, `repair_steps = 20`, seed 0:

| Metric | Value |
| :--- | ---: |
| constructive mean HV | 19.94 |
| constructive min HV | 7 |
| HV after one repair pass (mean) | 7.42 |
| HV after one repair pass (min) | 0 |
| seeded individuals reaching HV 0 | 9 / 50 (18%) |
| repair time | 35.8 ms/child |
| greedy build time | ~20–22 ms (microbenchmark) |

**Verdict:** constructive seeding alone does **not** make generation 0
feasible; the best seeded individual still has HV 7. One bounded-repair pass
over the same individuals makes 18% feasible and lowers the mean HV from 19.94
to 7.42. The full GA reaches HV 0 at generation 1 because it repairs a whole
generation of children, not because its starting population was already
feasible.

### 7.2 Population 50 vs 100

Both runs used seed 0 and stopped on `time_budget` at ~60.1 s.

| `population` | generations in 60 s | evaluations | best HV after gen 0 | first feasible gen | best HV | best soft cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 42 | 29,268 | 7 | 1 | 0 | **10.971** |
| 100 | 17 | 25,508 | 7 | 1 | 0 | 12.274 |

Population 50 produced 2.5x more generations and a 10.6% lower soft cost, while
both reached HV 0 at generation 1. This is the justification for lowering the
default `population` from the PRD's 100 to **50**.

### 7.3 Per-phase timing

| Phase | population 50 (s) | population 100 (s) |
| :--- | ---: | ---: |
| init (construction + evaluation) | 1.21 | 2.63 |
| selection | 0.11 | 0.10 |
| crossover | 0.16 | 0.15 |
| cache build | 13.19 | 12.30 |
| mutation | 11.74 | 10.85 |
| repair | 33.13 | 33.66 |
| bookkeeping | 0.29 | 0.18 |

Repair dominates (~55% of the 60 s), followed by cache builds and mutation.
Selection and crossover are negligible, so further tuning should target repair
cost/quality before selection operators.

### 7.4 `repair_fraction` sweep

Population 50, 60 s per run, seeds 0–2:

| `repair_fraction` | feasible seeds | best HV when infeasible | mean best soft cost | mean generations |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0 / 3 | 7, 10, 7 (mean 8.0) | 7,013–10,014 (penalty) | 95.3 |
| 0.25 | 3 / 3 | — | 11.387 | 59.7 |
| 0.50 | 3 / 3 | — | **11.075** | 44.0 |

Repair is essential: with it off, the GA runs ~95 generations but never reaches
HV 0, because mutation and crossover alone cannot remove all clashes.
`0.25` and `0.5` both reach HV 0 on every seed; `0.5` gives the better mean soft
cost (11.075 vs 11.387) with comparable first-feasible generations (0.5:
1–4; 0.25: 1–10). The default therefore stays **`repair_fraction = 0.5`**.

### 7.5 `scaled_150` timing

`data/scaled_150` has 384 events. Population 50, seed 0:

| Metric | Value |
| :--- | ---: |
| `build_context` | 105.6 ms |
| constructive build | 58.0 ms |
| `evaluate` | 10.6 ms |
| one generation (total, including init) | 4.259 s |
| init phase | 2.07 s |
| cache build | 0.46 s |
| mutation | 0.48 s |
| repair | 1.04 s |
| best HV after that generation | 4 |

The scaled dataset is roughly 1.5x the events and ~1.7x the `evaluate` time.
Including initialization, one generation at population 50 costs ~4.3 s; after
init the per-generation cost is ~2.2 s, so a 60 s budget yields roughly 25–27
generations. This is still enough to make progress, but Spec 7 should report the
lower generation count for scaled runs rather than promise the base-dataset
rate.

### 7.6 10-seed feasibility

Population 50, `repair_fraction = 0.5`, 60 s per seed:

| Metric | Result |
| :--- | ---: |
| seeds reaching HV 0 | **10 / 10** (seeds 0–9) |
| worst best-HV | 0 |
| mean best soft cost | 11.07 |
| mean generations | 43.3 |
| first-feasible generation range | 1–4 (mean 2.3) |

Acceptance criterion 10 (at least 9 of 10 seeds feasible) passes.

### 7.7 Final default decisions

- **Default `population` = 50.** Lowered from 100 because 50 produced more
  generations and a lower soft cost in the same 60 s, with the same
  first-feasible generation.
- **`repair_fraction` = 0.5.** Kept (see §7.4); repair is required for
  feasibility, and 0.5 gives the best measured mean soft cost.
- **Generation 0 verdict.** Constructive seeding + one repair pass reaches HV 0
  for only 9/50 (18%) individuals, so it does **not** make generation 0
  feasible by itself. The full GA reaches HV 0 at generation 1, and 10/10 seeds
  reach HV 0 within 60 s.
- All other defaults (A2, A3 and the parameter table in
  `timetabler/solvers/ga.py::DEFAULT_PARAMS`) are unchanged.

---

## 8. Test coverage map

| Spec test | Location |
| :--- | :--- |
| 1 params | `tests/test_solvers.py::test_resolve_params_defaults_and_validation` |
| 2 separable terms / `current_cost` | `test_separable_terms_sum_to_full_evaluation`, `test_current_cost_reads_cache_and_matches_evaluate` |
| 3 context / vector clashes / solver conflicts | `test_dom_static_matches_scalar_separable_cost`, `test_vector_clash_counts_matches_clash_count_for`, `test_conflict_event_indices_matches_pairwise_reference` |
| 4 constructive | `test_constructive_solutions_are_legal_and_reproducible`, `test_constructive_beats_random_and_is_fast` |
| 5 initial population / warm start | `test_initial_population_is_reproducible_and_sized`, `test_ga_warm_start_pads_and_truncates` |
| 6 selection / elites | `test_tournament_selection_ties_and_elites`, `test_roulette_favours_lower_cost`, `test_pick_parents_returns_distinct_indices` |
| 7 crossover | `test_crossover_children_are_in_domain_and_parent_genes`, `test_crossover_pc_zero_clones_and_mix_selects_operator`, `test_section_block_follows_any_section_rule` |
| 8 mutation | `test_mutation_zero_probability_is_a_no_op`, `test_mutation_stays_in_domain_and_keeps_cache_fresh`, `test_mutation_zero_weight_kinds_are_never_used`, `test_mutation_lab_swap_falls_back_on_theory_events`, `test_mutation_lab_swap_falls_back_without_labs` |
| 9 repair | `test_repair_removes_hand_built_clash`, `test_repair_never_increases_hv_over_random_children`, `test_repair_is_deterministic_given_its_stream`, `test_repair_fraction_zero_records_zero_attempts` |
| 10 diversity | `test_diversity_matches_bruteforce_hamming` |
| 11 determinism | `test_ga_is_deterministic_for_the_same_seed`, `test_ga_time_budget_is_flagged_non_deterministic` |
| 12 stop reasons | `test_ga_stop_reasons` |
| 13 result schema | `test_ga_result_schema_and_history_invariants` |
| 14 ablations | `test_ga_ablations_run` |
| 15 tiny end-to-end | `test_ga_reaches_feasibility_on_tiny_dataset` |
| 16 base integration (`slow`) | `test_base_run_is_verified_and_reports` |
| 17 static guards | extended `test_no_global_random.py`, `test_no_forbidden_imports.py` |

---

## 9. Open items / handoff

- Spec 4 should import shared types from `timetabler.solvers` and pass its own
  stream names through `make_streams(seed, names)`.
- Spec 5 can reuse `LightOccupancy`, `conflict_event_indices`,
  `vector_clash_counts`, `repair` and `solve_from`.
- Spec 7 should use `max_evaluations` for deterministic E1–E4 comparisons and
  `time_budget_s` for equal-time runs; `operator_stats` and `timing` are already
  in `extra`.
- The `slow` base test is excluded with `pytest -m "not slow"`.

---

## 10. Spec 4 — Simulated Annealing implementation

Spec 4 adds `timetabler/solvers/sa_schedule.py` (temperature schedules and
calibration), `sa_moves.py` (weighted neighbourhood selection and conflict
bias), and `sa.py` (the SA driver and `solve_from` restricted-search API).
`tests/test_sa.py` covers schedule math, calibration, Metropolis stream use,
move-selection properties, exact budgets, reheating/stagnation gates,
determinism, warm starts/locked events, schema parity and the verified base
integration run. `scripts/profile_sa.py` is a manual, non-pytest benchmark.

### 10.1 Decisions B1–B7

| Decision | Final choice | Reason / measurement |
| :--- | :--- | :--- |
| B1 — cooling | `cooling="budget"` by default; geometric remains selectable | `alpha=0.999` would require about 1.7M moves to cool to `T_min`; the budget schedule reaches its floor within the run budget. |
| B2 — calibration | Calibrate on worsening moves with `d_hv <= 0`, target acceptance 0.8; fallback `T0=0.05` only if no worsening samples exist | Hard-adding moves have a delta dominated by `W_H`; including them would set a temperature around the hard penalty and randomize soft search. Bisection achieved 0.8 within `1e-6` on the measured datasets. |
| B3 — move mix / bias | Relocate/swap/room/day/lab-swap = `0.40/0.25/0.15/0.10/0.10`; `conflict_bias_q=0.5` | PRD proportions. A 100k-draw test measured `0.3997/0.2504/0.1495/0.0988/0.1016` for the weighted kind sampler. |
| B4 — moves per temperature | `max(20, round(1.0 * num_events))` | Retains one pass over the event count per temperature step, with a useful floor for small test problems. |
| B5 — reheating / stagnation | patience 40 steps, beta 0.3, max 2 reheats, no reheat at/after 80% progress; stagnation only after 50% progress and after reheats are exhausted | Prevents declaring convergence while still hot or while an allowed reheat remains. Tests verify each gate and budget-schedule rebasing. |
| B6 — evaluation counting | 1 full initial evaluation; 1 delta evaluation per `delta_total`, calibration included; no second count for applying an accepted move; final verify/recompute excluded | Same counted unit as GA; `max_evaluations` is exact, including calibration. If it is smaller than requested calibration work, calibration is clamped to the remaining count. |
| B7 — default budget | `max_evaluations = 75000` | Three sequential single-process 60 s runs on the idle profiling machine reached **77,928**, **78,060**, and **77,738** evaluations (seeds 0–2). Median = **77,928**; rounded down to the nearest 5,000 gives 75,000. Raw values are recorded here. |

### 10.2 Profiling report

Measurements below were made on the same machine as the Spec 3 profiling,
single-process for throughput and B7 counts, with no concurrent benchmark
workers. The independent final-default feasibility sweep used parallel processes
as allowed by Spec 4.

**Single-process base throughput, seed 0, 60 s wall-clock:**

| Measure | Result |
| :--- | ---: |
| Evaluations (1 full + deltas) | 77,928 |
| Iterations / second | 1,297.0 |
| Mean delta evaluation time | 0.645 ms |
| Proposal time | 6.224 s (10.6% of measured loop time) |
| Delta time | 49.921 s (85.3%) |
| Apply time | 2.223 s (3.8%) |
| Conflict refresh | 0.140 s (0.2%) |
| Bookkeeping | 0.042 s (0.1%) |
| Final HV / soft cost | 0 / 7.518 |
| Post-feasible proposals adding HV | 72,200 / 76,599 (94.3%); accepted 0.0% |
| Post-feasible acceptance of other proposals | 57.9% |

Conflict refresh was far below the requested ~15% threshold, so the public
`conflict_events` path was retained; it was not changed to
`conflict_event_indices(LightOccupancy)`. The throughput seed's acceptance
trajectory moved from 0.200 at the first 255-move step to around 0.02–0.06 in
the feasible cooling phase; best soft cost decreased from 13.019 at iteration
1,275 to 7.518 at iteration 77,427.

**Automatic calibration (500 proposals each, seed 0):**

| Dataset | Events | `T0` | Achieved acceptance | Worsening samples used |
| :--- | ---: | ---: | ---: | ---: |
| `data/base` | 255 | 0.2188 | 0.8000 | 41 / 500 |
| `data/scaled_50` | 129 | 0.3982 | 0.8000 | 64 / 500 |
| `data/scaled_150` | 384 | 0.0923 | 0.8000 | 45 / 500 |

**B7 raw evaluation counts, 60 s each, sequential:**

```text
seed 0: 77,928
seed 1: 78,060
seed 2: 77,738
median: 77,928
median rounded down to nearest 5,000: 75,000
```

**Final default feasibility/quality check:** 10 parallel independent seeds,
each run with `max_evaluations=75000` (default budget):

| Metric | Result |
| :--- | ---: |
| Feasible seeds | **10 / 10** |
| Mean soft cost | **7.659** |
| Minimum soft cost | **7.261** |
| Maximum soft cost | **8.175** |
| Mean evaluations | **75,000** |
| GA reference mean soft cost at 60 s | **11.07** |

The final default met the feasibility and quality targets, so the conditional
reduced-`hard_weight` experiment was not triggered. No result from the earlier
3-second smoke check is used as a finding or tuning decision.

### 10.3 Spec 4 deviations and implementation notes

| Deviation / clarification | Measured reason or correctness evidence |
| :--- | :--- |
| B7's placeholder default of 60,000 is replaced by 75,000. | This is the specified profile-derived decision: median single-process 60 s count was 77,928, rounded down to 5,000. |
| The final default feasibility sweep uses an exact 75,000-evaluation cap rather than a time cap. | This checks the finalized default and is deterministic; mean evaluations were exactly 75,000. The separate B7 and throughput measurements remain single-process, time-budgeted measurements. |
| Calibration is clamped to available evaluation budget, including a zero-sample calibration if the initial full evaluation exhausts the cap. | Keeps `max_evaluations` exact even when it is smaller than `calibration_moves`; regression tests cover caps of 1 and 100 and verify exact counts. This is consistent with the explicit budget requirement. |
| `sample_legal_move(..., allowed=...)` appends the optional filter to the existing signature, and applies it to both selected events and swap partners. | Backward-compatible when omitted; 2,000 filtered SA proposals were checked with no locked-event violations, and omitted/explicit-`None` sampling was compared under identical RNG streams. |
| A bounded guard stops with `stagnation` after more than `max(1000, moves_per_temp)` consecutive failed proposals. | Without it, a neighbourhood with no legal proposal would make no counted progress and could loop forever; failure is counted separately and does not inflate evaluations. The guard did not fire in the measured base run, which stopped at its wall-clock budget. |
| `extra["eval_time_ms"]` is mean time inside counted `delta_total` work, including calibration, not total wall time divided by all evaluations. | The separate timing table reports proposal/apply/conflict/bookkeeping overhead; on base, delta work averaged 0.645 ms while total throughput was 1,297 iterations/s. |
| The debug conflict-cache assertion and full-evaluation drift check are opt-in (`_debug_check_conflicts=True`). | They are test diagnostics and would otherwise add repeated full conflict scans/evaluations to production throughput. The short debug tests passed; production refresh measured 0.2% of loop time. |

No search-logic change was made in response to the conditional reduced-hard-
weight clause: the 10-seed final-default check achieved 10/10 feasible and mean
soft cost 7.659, below the GA reference 11.07.

### 10.4 Spec 4 test coverage snapshot

The full repository suite, including both slow base integration tests, passed
**101 tests** after the final `max_evaluations=75000` default was set.

---

## 11. Spec 5 — Dynamic re-scheduling (repair, versions and diff)

### 11.1 Decisions C1–C9

| # | Decision | Implemented default | Why / how to change |
| :--- | :--- | :--- | :--- |
| C1 | Repair signature | `repair(problem, solution, disruption, params=None, seed=0)` | PRD omits the problem and seed; both are needed to name events/domains and to make Level 3 reproducible. |
| C2 | Perturbation baseline | Original placements; directly hit events get a provisional legal placement only to keep the cache valid. | Keeps `δ(e)` meaningful and prevents an illegal baseline placement from corrupting cache-based deltas. |
| C3 | Level 1 | Exhaustive over the new domain, keyed by `d_total + lambda*delta`, tie `(delta, start, room)`. | A domain is small and a delta is cheap; exhaustive search subsumes the PRD "cheap alternative first" pass. |
| C4 | Level 2 | Depth 2, top 10 candidates, at most 2 blockers, exact rollback. | Bounds branching while allowing one blocker (and one nested blocker) to move. |
| C5 | Level 3 | Shared SA, `A ∪ unlock_neighbourhood`, capped at 80 neighbours, 2,500 evaluations / 2 s. | Reuses Spec 4's move and acceptance logic; the penalty hook keeps the search minimal-change. |
| C6 | Report neighbourhood | `A` plus events sharing a teacher/section within ±1 day. | Including room type in the report metric would make the "about 10% moved" target meaningless. |
| C7 | Impossible detection | Spec 1 pre-check, then `EmptyDomainError`. | Returns actionable explanations without running a solver. |
| C8 | Soft-cost delta | Old and new problems each use their own static normalisers. | `delta_soft` is the honest planner-facing number; E9 compares repair/full-resolve on the same new problem. |
| C9 | Versions/diff location | `timetabler/repair/versions.py`, GUI-free. | Spec 6 only displays snapshots and CSV rows. |

**Final delta scale (ASSUMPTION, no advisor meeting).** `event_delta` uses room-only = 1, same-day slot change = 2, day change = 3, plus `sections - 1` for shared events. This is the PRD assumption and is final for the experiment pass; the scale lives only in `timetabler/repair/perturbation.py` so it can be changed in one place.

### 11.2 Implementation notes and explicit deviations

| Item | Reason / evidence |
| :--- | :--- |
| Level 2 rollback uses `undo_move` tokens as the primary mechanism, plus a penalty snapshot and a changed-reason snapshot. | Each tentative move appends its exact undo token; a failed attempt pops every token back to the transaction depth. The test also rebuilds the cache with `build_cache` and compares occupancy tables/signature after the failure. |
| A Level 2 attempt that starts with an unevaluated solution calls `evaluate` once. | `delta_total` requires a cached breakdown, not only occupancy; this preserves exact rollback and keeps the full-evaluation count honest. |
| Version numbers are monotonic and never reused after an undo + new apply truncates the redo tail. | `VersionStore` keeps a private `_next_version`; history labels make the truncation visible. Tests assert `[0, 2]` after undo → apply immediately after `v1`. |
| `diff_solutions` emits deterministic default `level=1, reason="directly_hit"` metadata; `repair` overlays the achieved level/reason with `dataclasses.replace`. | Keeps the independent diff usable as a structural oracle while the result still reports `ejected_blocker` / `neighbourhood_reopt` correctly. |
| `EventChange` was extended additively with `course_id`, `teacher_id` and `sections`. | Required by the fixed CSV columns; defaults keep the oracle constructor backwards-compatible. |
| `apply_disruption` copies `availability` and `rooms` dictionaries before updating them. | The input dataset and the old `Problem` are never mutated; purity tests compare the original objects. |
| Level 3 warning is emitted only when an event outside `A` actually moves. | Matches the Spec wording "Level 3 used: k events outside the directly affected set moved". |
| Full re-solve's result has `level_reached=0` while its `changes` carry fallback `level=3` / `neighbourhood_reopt` metadata. | `EventChange.level` is defined as 1–3; `level_reached=0` is the Spec 5 marker that the change came from a whole-problem solve, not a repair tier. |
| `random_disruption` rejects no-op draws with the GUI preview and redraws. | Keeps the E9 denominator meaningful; the deterministic-rng test covers 200 draws and both kinds/all scopes. |

### 11.3 Profiling report

Environment: base dataset (255 events), one feasible baseline from the Spec 2 witness (3.67 s), seeded `20261208`. 20 repairs, alternating teacher-removal and room-closure, scope `day` except every fifth scenario `slots` (2–3 periods). Full re-solve comparison used SA with `max_evaluations=5000`, `time_budget_s=15` (reduced whole-problem budget), warm and cold, first five scenarios.

**Repair aggregate (teacher / room / overall):**

| Group | n | Success | Moved median / mean | Median moved fraction | Median `delta_soft` | Runtime median / mean | Level distribution |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Teacher | 10 | 10 / 10 | 2.0 / 2.60 | 0.131 | -0.100 | 0.429 / 0.529 s | L1=6, L2=4 |
| Room | 10 | 10 / 10 | 2.0 / 3.40 | 0.111 | -0.113 | 0.422 / 0.525 s | L1=9, L2=1 |
| Overall | 20 | 20 / 20 | 2.0 / 3.00 | 0.118 | -0.104 | 0.422 / 0.527 s | L1=15, L2=5 |

No scenario needed Level 3 in this draw. The median moved fraction was 0.118, slightly above the PRD's rough "about 10%" target; room closures are reported separately because they are the harder case.

**Repair vs full re-solve (first 5; reduced SA budget 5,000 evaluations / 15 s):**

| idx | kind | repair moved | warm moved | cold moved | repair `delta_soft` | warm `delta_soft` | cold `delta_soft` | repair s | warm s | cold s |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | teacher day | 1 | 63 | 251 | -0.021 | -1.339 | -4.039 | 0.418 | 4.727 | 5.148 |
| 1 | room day | 6 | 68 | 251 | -0.214 | -2.011 | -3.768 | 0.403 | 4.753 | 5.053 |
| 2 | teacher day | 2 | 86 | 254 | -0.190 | -1.899 | -3.499 | 0.397 | 4.902 | 5.377 |
| 3 | room day | 1 | 73 | 253 | -0.003 | -2.115 | -3.808 | 0.422 | 4.820 | 5.304 |
| 4 | teacher slots | 1 | 76 | 250 | +0.135 | -2.825 | -3.274 | 0.398 | 4.777 | 5.419 |

All five warm/cold solves reached HV 0. Full re-solve improves soft cost much more but moves 63–254 events instead of 1–6, which is the intended trade-off. The raw script output is reproducible with:

```bash
python scripts/profile_repair.py
```

**Phase 4 Level-1-only checkpoint (before Levels 2–3):** 20 scenarios, 10 teacher-day and 10 room-day. Teacher: 8/10 reached HV 0, median moved 2.0, median runtime 0.455 s. Room: 7/10 reached HV 0, median moved 5.0, median runtime 0.492 s. Overall 15/20. The final 20/20 aggregate above is after Levels 2–3 were added.

### 11.4 Spec 5 test coverage snapshot

After the final implementation the fast repair suite (`tests/test_repair.py`) passes **32 tests**, including one `@slow` 20-scenario base test. Static guards cover forbidden solver imports, repair public-package imports, and unseeded global randomness in `timetabler/repair/`. The full repository suite, including the slow Spec 4/5 base tests, passed **142 tests in 253.63 s** (`142 passed in 253.63s (0:04:13)`) at the final gate.

---

## 12. Spec 6 — Streamlit GUI and run registry

| # | Decision | Implemented default | Why / how to change |
| :--- | :--- | :--- | :--- |
| U1 | Business/UI logic boundary | Pure functions in `app/services/`; pages only orchestrate/render | Services run without Streamlit and are testable without a browser. |
| U2 | Stop semantics | Background worker thread + cooperative solver callback | A Streamlit rerun cannot interrupt an inline solver call. Worker threads never call `st.*`. |
| U3 | Hosted caps | `TIMETABLER_HOSTED=1`, 60 s and 20,000 evaluation caps, one active run | Bounds compute on the free hosted tier; displayed result retains the solver's determinism flag. |
| U4 | Shared registry location | `timetabler/experiments/` created by Spec 6 | Spec 7 extends these public APIs and preserves JSON record keys. |
| U5 | Grid detail interaction | Native escaped HTML tooltip + selectable event dataframe | Streamlit's raw HTML renderer cannot report cell clicks. |
| U6 | Penalty attribution | Exact weighted notes only for S3/S7/S8/S9/S11; context notes otherwise | Avoids inventing event-level blame for group-level terms. |
| U7 | Apply repair | Current session adopts the disrupted problem and dataset | Later solving/views must respect the external closure; VersionStore undo restores the prior problem too. |
| U8 | HTML safety | One `unsafe_allow_html` grid renderer; escape all uploaded strings | Enforced by AST and hostile-title tests. |
| U9 | Compare both solvers | Sequential GA then SA on the same problem and budget mode | Avoids concurrent CPU contention; an outer worker keeps Stop functional. |
| U10 | Demo inputs | Generate `demo_defects.zip` and `demo_fixed.zip` via `scripts/make_demo_assets.py` | Reproduces the upload/validation portion of the live demo. |
| U11 | Manual editing | Deferred optional selectbox editor | No P0 acceptance criterion or other page depends on it. |

Additional implementation notes: fingerprints cover the effective reweighted
problem config by snapshotting `problem.dataset` with `problem.config`; public
`dataset_fingerprint(dataset)` remains one-argument. ZIP members are read without
extraction, using a running uncompressed-byte cap; duplicate whitelisted
basenames are rejected. Streamlit 1.68, Plotly 7.2 and Matplotlib 3.11 installed
successfully in the available Python 3.14.4 environment; app dependencies remain
outside `timetabler/`.

---

## 13. Spec 7 — experiments, statistics and report assets

### 13.1 Final decisions (X1–X10)

These defaults implement the corrected Spec 7 and are **final for the experiment
pass** (no advisor meeting was held; see “Final assumptions” above). They are
recorded here so the pass can be replayed and audited.

| # | Decision | Implemented default | Why / how to change |
| :--- | :--- | :--- | :--- |
| X1 | Seed convention | `SEEDS = 0..9`; E5 uses 0–4, E8 0–2, E9 0–19 | Matches the suite counts in §5; change centrally in `suites.py`. |
| X2 | Dataset ladder | `base`, `scaled_50`, `scaled_150` from the frozen generator | Gives three problem sizes for E4 without regenerating data. |
| X3 | Budgets | `T=60 s`, `T_short=30 s`, `N=30,000` evaluations, E7 stress 5 s/10 s, E9 resolve 20,000 evaluations | Headline time-mode comparison plus an evaluation-mode control. |
| X4 | GA/SA twins | Same datasets, seeds, budgets and weights in E1 | Any GA–SA difference is attributable to the solver, not inputs. |
| X5 | E5 sensitivity | One-factor-at-a-time on the base dataset, E5 seeds 0–4 (100 runs) | Keeps the exploratory design interpretable at a fixed compute cost. |
| X6 | E6 allocation | Time and evaluations modes on the base dataset | Separates statistical significance from budget-mode effects. |
| X7 | E7 stress | Two stress configs: 5 s on `base`, 10 s on `scaled_150` | Produces both feasible and infeasible runs for T6/F6. |
| X8 | Stress calibration | Final **base@5 s / scaled_150@10 s** after the measured attempt below | Infeasible runs do occur, so no tightening was applied. |
| X9 | Report archive | `report-pack` copies assets only; `--archive-runs` adds a ZIP of `runs/` | Avoids duplicating dataset snapshots by default while keeping a one-flag archive option. |
| X10 | Statistics | Two-sided alpha 0.05, Holm adjustment within each family, Cliff's delta with magnitude label, seeded percentile bootstrap (2,000 draws) for median differences | All inferential code is in `analysis/stats.py`; tests compare against scipy or hand-computed values. |

Additional implementation decisions:

- **E3 serial timing is inside the main plan.** Its six runs (`timing-serial`
  config keys, seeds 0–2 for GA and SA) are counted (282 planned tasks total) and
  are executed in stage 2 with `workers=1`, after every other stage. This keeps
  the serial timing check honest without a separate command.
- **E9 reuses the E1 SA evals seed-0 run as its baseline** instead of duplicating
  it. `verify-results` and `analyze` assert that this baseline has
  `hard_violations == 0`; if that ever fails, the pipeline reports it rather than
  fabricating a baseline.
- **Smoke mode** uses `scaled_50`, seeds 0–1, 3 s time budgets, 2,000 evaluations
  and two E9 scenarios (12 solve tasks, 16 stored records). The eval budget was
  raised from 1,000 to 2,000 because 1,000 produced an infeasible SA baseline in
  rehearsal.
- **Dry-run estimate calibration.** `estimate_plan` uses measured per-evaluation
  costs (GA ≈2.1 ms, SA ≈0.77 ms) and an E9 resolve cost of ≈16 s; the corrected
  dry-run estimate is **153 min sequential** (Spec 7 compute table: ≈162 min).
- **Static-import boundary.** `matplotlib`/`plotly` are allowed only in
  `timetabler/experiments/analysis/figures.py`; scipy only in
  `analysis/stats.py`; `timetabler/experiments/__init__.py` does not import either.

### 13.2 X8 stress calibration (measured before freeze)

Command (12 short runs, four workers):

```bash
python -m timetabler.experiments run --suite e7 --seeds 0-2 --workers 4 \
  --stress-base-s 5 --stress-scale-s 10 \
  --results-dir results_calibration/attempt1 --allow-dirty --no-analyze
```

Measured 12/12 completed in 41.74 s (sequential estimate 90 s). Hard violations
by config and seed:

| Config | Algorithm | Seed 0 | Seed 1 | Seed 2 | Infeasible |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `stress-time5-base` | GA | 0 | 2 | 2 | 2/3 |
| `stress-time5-base` | SA | 0 | 0 | 0 | 0/3 |
| `stress-time10-scaled_150` | GA | 0 | 6 | 6 | 2/3 |
| `stress-time10-scaled_150` | SA | 0 | 0 | 0 | 0/3 |

In total **4 of 12** calibration runs were infeasible at the base@5 s and
scaled_150@10 s settings, so the required evidence existed and no tightening
attempt was needed. The final X8 choice is therefore these same budgets. Repair
records from the stress runs are not counted in `results/`; calibration stayed in
the git-ignored `results_calibration/` directory.

### 13.3 Spec 7 test coverage and rehearsal snapshot

The fast Spec 7 subset covers statistics against scipy/hand values, suite counts
and unique run IDs, GA/SA twins, stage ordering, schemas/CSV round-trips,
tables/figures/summary, dry-run determinism, resume/retry and static guards. The
slow `tests/test_experiments_pipeline.py` runs the 12-task smoke pipeline end to
end, verifies all 16 stored records, replays two deterministic evaluation runs,
packs the report and proves that `verify-results` exits non-zero after a placement
is tampered with.

Final gate numbers after the complete implementation:

- full suite: **224 passed in 398.72 s** (0:06:38); fast subset **219 tests**,
  slow subset **5 tests**;
- CLI smoke rehearsal: **12/12 tasks completed in 41.85 s**,
  **16 records** independently verified, **2** deterministic runs replayed,
  report pack written;
- real-suite `--dry-run`: E1 40, E3 6, E4 40, E5 100, E7 40, E8 36, E9 20,
  **282 tasks**, **153.0 min sequential** (≈2.55 h; Spec 7 table ≈2.7 h);
- preflight calibration on the 8-core machine with 2 workers: serial
  1083.2 evals/s, parallel 1052.5 evals/s, ratio 0.972 (no warning).

The real 282-task pass ran under the final assumptions recorded at the top of this file. One E9 scenario was initially recorded as a task failure and was later retried on its own; see §13.4.

### 13.4 E9 impossible scenario outcome (2026-12-11)

The full pass initially failed while recording
`exp-e9-scenario7-teacher_unavailable-s7`. `random_disruption` intentionally
permits a whole-week teacher unavailability; for scenario 7 it selected
`T-035`, leaving a teacher assigned 6 weekly slots but 0 available. The
pre-check correctly returned `E_TEACHER_OVERLOAD` and six unplaceable events,
so repair status was `impossible` with no solution. The experiment worker
incorrectly called `save_repair_run` for that no-solution result, which raised
`ValueError: cannot save a repair run without a solution`. The impossible
full-resolve branch also needed its `neighbourhood_days` context supplied by
the worker to construct its diagnostic result.

The worker now records all three E9 strategies as `impossible` rows with
measured runtime/evaluations, empty solution-dependent metrics, and a
reason-bearing `.impossible.json` outcome sidecar; it does not call
`save_repair_run`. Resume and verification recognize these outcomes, and
analysis counts them as unsuccessful while excluding them from movement
statistics. Scenario 7 was the only experiment task retried (the other 19 E9
scenarios were skipped); no other solver or experiment run was changed. E9
therefore contains one impossible scenario by design of `random_disruption`,
and the E9 success-rate denominator remains 20.
