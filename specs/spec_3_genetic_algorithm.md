# Spec 3: Genetic Algorithm Solver, Shared Solver Infrastructure & Constructive Heuristic

- **Module Paths:** `timetabler/solvers/` (`common.py`, `constructive.py`, `ga_operators.py`, `ga.py`)
- **Target Timeline:** Week 2, Days 8–10 (can start as soon as Spec 2 passes its acceptance criteria)
- **Depends on:** Spec 1 (`Dataset`, `load_dataset`), Spec 2 (`Problem`, `Solution`, `Move`, `evaluate`, `delta_total`, `apply_move_inplace`, `verify`, `clash_count_for`, `conflict_events`, `sample_legal_move`, `most_constrained_order`, `random_solution`)
- **Dependencies:** `numpy>=1.24`, `pytest` (Zero forbidden solver libraries)
- **Consumed by:** Spec 4 (SA reuses `common.py` and `constructive.py` unchanged), Spec 5 (Repair uses `solve_from` as warm-start fallback), Spec 6 (GUI), Spec 7 (Experiments E1–E8)

---

## 1. Objective & Scope

Implement the **Genetic Algorithm** exactly as described in PRD §4.5, plus the pieces that Spec 4 (SA) must share so the two algorithms are compared fairly:

1. **Shared solver types** (`common.py`): `ProgressEvent`, `SolveResult`, `StopReason`, evaluation/time budget tracking, history sampling, seed-stream derivation, and a `SolverContext` with numpy mirrors for fast inner loops. **Spec 4 imports these; it does not redefine them.**
2. **Constructive heuristic** (`constructive.py`): most-constrained-first, conflict-aware greedy placement with a restricted candidate list. Used for ≥50% of the GA's initial population **and** as SA's initial state (PRD §4.6).
3. **GA operators** (`ga_operators.py`): tournament/roulette selection, elitism, section-block and uniform crossover, five mutation operators, bounded min-conflicts repair, exact population diversity.
4. **GA driver** (`ga.py`): `solve(problem, params, seed, callback) -> SolveResult` with the frozen shared signature, five termination reasons, per-generation logging, and deterministic behaviour for generation- or evaluation-limited runs.

**Non-goals:** SA (Spec 4), repair tiers for disruptions (Spec 5), GUI (Spec 6), run registry / plots / statistics (Spec 7). The GA only returns a `SolveResult`; persisting it is Spec 7's job.

**Fairness principle:** the GA, SA and (later) repair evaluate with the same `Problem`, the same `evaluate`/`delta_total` core, and the same `SolveResult` schema. Any extra advantage a solver gets must come from its search logic, never from its bookkeeping.

---

## 2. File Structure

```text
timetabler/solvers/
├── __init__.py          # Exports ga, SolveResult, ProgressEvent, StopReason, constructive_solution, greedy_solution
├── common.py            # Shared types, SolverContext, Budget/EvalCounter, history sampler, seed streams
├── constructive.py      # greedy_solution(), constructive_solution(), initial_population()
├── ga_operators.py      # selection, crossover, mutation, repair, diversity
└── ga.py                # DEFAULT_PARAMS, resolve_params(), solve(), solve_from()

tests/
├── test_solvers.py              # GA + constructive + common tests (Spec 4 appends SA tests here)
└── test_no_global_random.py     # (existing) extend its scan roots to include timetabler/solvers/
pytest.ini                       # register the `slow` marker
```

---

## 3. Required Additions to Spec 2 (small, additive)

Spec 3 needs three read-only helpers that Spec 2 either has internally or can expose in a few lines. Add them to `timetabler.constraints` and export them; they must not change any existing signature.

```python
# constraints/evaluator.py
def current_cost(problem: Problem, solution: Solution) -> tuple[float, int]:
    """(total_cost, hard_violations) read from the solution's cache in O(1).
    Builds the cache first if it is missing. Must equal evaluate(...).total / .hard_violations
    within 1e-9 (tested)."""

# constraints/soft.py
def separable_soft_raw(problem: Problem, event_idx: int, placement: Placement) -> dict[str, float]:
    """Raw S3, S7, S8, S9, S11 contribution of ONE event at ONE placement.
    These five terms are separable per event (they do not depend on other events), which
    is what lets the constructive heuristic and repair score a placement without a full recompute."""

# model/solution.py  (if not already exposed)
Solution.from_placements(placements: Sequence[Placement]) -> Solution
```

Test (in `test_solvers.py`): for 200 random solutions, `sum over events of separable_soft_raw(...)[Si]` equals `evaluate(...).soft_raw[Si]` for `S3, S7, S8, S9, S11` within 1e-9.

---

## 4. Shared Infrastructure (`timetabler/solvers/common.py`)

### 4.1 Types (frozen: Spec 4, 5, 6, 7 depend on these)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

StopReason = Literal[
    "max_generations",     # GA: generation cap (SA uses "max_iterations")
    "max_iterations",
    "time_budget",
    "max_evaluations",
    "stagnation",
    "temperature_floor",   # SA only
    "callback_stop",       # callback returned False
]

@dataclass(frozen=True)
class ProgressEvent:
    algorithm: Literal["ga", "sa"]
    step: int                    # generation (GA) or iteration (SA)
    elapsed_s: float
    evaluations: int
    best_cost: float
    best_hv: int
    best_soft: float             # best_cost - hard_weight * best_hv
    current_cost: float          # GA: population mean cost; SA: current state cost
    extra: dict[str, float]      # GA: worst, diversity, feasible_count; SA: temperature, acceptance_rate

@dataclass
class SolveResult:
    algorithm: Literal["ga", "sa"]
    best_solution: Solution
    best_cost: CostBreakdown             # evaluate(problem, best_solution), recomputed from scratch at the end
    verification: VerificationReport     # verify(problem, best_solution)
    feasible: bool                       # == verification.is_feasible
    history: list[dict[str, float]]      # sampled to <= 2000 rows, columns fixed per algorithm (see 4.5)
    runtime_s: float
    seed: int
    params: dict[str, Any]               # the fully RESOLVED params (defaults filled in), JSON-serialisable
    evaluations: int                     # full_evaluations + delta_evaluations
    full_evaluations: int
    delta_evaluations: int
    stop_reason: StopReason
    time_to_first_feasible_s: float | None
    evals_to_first_feasible: int | None  # deterministic twin of the time metric
    deterministic: bool                  # False iff a wall-clock budget decided the stop
    extra: dict[str, Any] = field(default_factory=dict)   # operator_stats, timing, final_population_stats

    def to_dict(self) -> dict[str, Any]: ...   # JSON-safe summary WITHOUT placements (run records are Spec 7)

SolveCallback = Callable[[ProgressEvent], bool] | None
```

### 4.2 Evaluation counting (the fair-comparison unit)

PRD §6.1 requires equal budgets in wall-clock **and**, separately, in cost evaluations. Define the counter once:

- `full_evaluations` += 1 for every cache build / `evaluate` / `current_cost` call that had to compute a solution's cost from scratch (initial individuals, crossover children, SA's initial state).
- `delta_evaluations` += 1 for every `delta_total` call **and** for every in-place move whose cost update is used (GA mutation and repair moves).
- `evaluations = full + delta`. Both counts are reported so the report can state honestly that one delta is cheaper than one full evaluation.
- `max_evaluations` is checked after **each** counted evaluation, so a run stops exactly at the budget, not at the end of a generation.

```python
class EvalCounter:
    full: int; delta: int
    def add_full(self, n: int = 1) -> None: ...
    def add_delta(self, n: int = 1) -> None: ...
    @property
    def total(self) -> int: ...
```

### 4.3 Budget

```python
class Budget:
    def __init__(self, time_budget_s: float | None, max_evaluations: int | None, counter: EvalCounter): ...
    def exhausted(self) -> StopReason | None      # "time_budget" / "max_evaluations" / None
    elapsed_s: float                               # time.perf_counter() based
```

Any run whose `StopReason` is `"time_budget"` sets `SolveResult.deterministic = False`.

### 4.4 Seed streams (common random numbers)

All randomness derives from `np.random.SeedSequence(seed).spawn(k)`, one named stream per concern:

```python
def make_streams(seed: int) -> dict[str, np.random.Generator]
# keys: "init", "selection", "crossover", "mutation", "repair"
```

Why: changing `p_m` in an E5 sensitivity run must not also change the initial population or the selection draws. Independent streams make single-factor ablations genuinely single-factor. Spec 4 adds its own named streams (`"moves"`, `"accept"`, ...) through the same function.

### 4.5 Fixed history columns (Spec 7 writes these straight to CSV)

- **GA:** `generation, evaluations, elapsed_s, best_cost, mean_cost, worst_cost, best_hv, best_soft, diversity, feasible_count`
- **SA (Spec 4):** `iteration, evaluations, elapsed_s, temperature, current_cost, best_cost, best_hv, best_soft, acceptance_rate`
- `history_sample(rows, max_rows=2000)` keeps the first row, the last row, and an evenly spaced subset; it never drops the row where the first feasible solution appeared.

### 4.6 `SolverContext` (numpy mirrors, built once per `solve`)

Domains are canonical tuples in `Problem`; inner loops need arrays. The context is created inside `solve` and **passed explicitly** to operators (no module-level cache keyed on `id(problem)`).

```python
@dataclass(frozen=True)
class SolverContext:
    problem: Problem
    dom_start: tuple[np.ndarray, ...]      # per event: int32 starts, aligned with problem.domains order
    dom_room: tuple[np.ndarray, ...]       # per event: int32 room indices
    dom_static: tuple[np.ndarray, ...]     # per event: float64 weighted separable soft cost per placement
    event_cells: tuple[np.ndarray, ...]    # per event: arange(duration) offsets
    slots_per_day: int
    total_slots: int
    hard_weight: float
    has_h10_rules: bool

def build_context(problem: Problem) -> SolverContext
```

`dom_static[e][k] = sum_{i in {3,7,8,9,11}} w_i * separable_soft_raw(...)[Si] / soft_norms[Si]` for placement `k` of event `e`. These are the **exact** weighted contributions of the separable terms, so ranking placements by `dom_static` never contradicts the real cost on those terms.

```python
def vector_clash_counts(ctx: SolverContext, occ: "LightOccupancy", event_idx: int, exclude_current: Placement | None) -> np.ndarray
```

returns, for **every** placement in the event's domain at once, the marginal number of H1+H2+H4 incidents (teacher + room + sum of attached sections, over the occupied slots, excluding the event itself if `exclude_current` is given). Marginal HV of adding one event to a slot that already holds `c` others is exactly `c`, so this equals the true HV increase under decision D8. `LightOccupancy` is a tiny numpy occupancy (teacher/section/room count tables) owned by the solver layer; it is **not** `solution._cache` and may be rebuilt freely. When `ctx.has_h10_rules` is true, repair and construction fall back to `clash_count_for` + `delta_total` (correct but slower; documented).

Test: for sampled events on random solutions, `vector_clash_counts` equals Spec 2's `clash_count_for` for **every** placement in the domain.

---

## 5. Constructive Heuristic (`timetabler/solvers/constructive.py`)

```python
def greedy_solution(problem: Problem, ctx: SolverContext | None = None) -> Solution
def constructive_solution(problem: Problem, seed: int, rcl_size: int = 3,
                          order_noise: float = 0.1, ctx: SolverContext | None = None) -> Solution
def initial_population(problem, ctx, size: int, constructive_fraction: float, streams: dict) -> list[Solution]
```

### 5.1 Algorithm

1. **Event order:** start from `most_constrained_order(problem)` (smallest domain first; labs and shared electives naturally come early). For `constructive_solution`, add seeded jitter: `key = position + U(0, order_noise * |E|)` and sort by key (ties by event index). `order_noise=0` -> base order.
2. For each event in order, score **every** placement in its domain at once: `score = hard_weight * clash_count + dom_static` (vectorised).
3. Choose uniformly at random among the `rcl_size` best **distinct scores** (restricted candidate list). `rcl_size=1` is pure greedy.
4. Commit the placement to the `LightOccupancy` and continue.
5. Return a domain-legal `Solution` (clashes are possible; they are counted, not forbidden, and the GA/SA remove them).

`greedy_solution` is `constructive_solution` with `rcl_size=1`, `order_noise=0`: **seed-independent** and deterministic. It is the baseline row in the report ("what does search add over a greedy start?").

### 5.2 `initial_population`

- `n_constructive = ceil(constructive_fraction * size)` constructive individuals (each with its own derived seed, varied `rcl_size` in `{2, 3, 4}` and `order_noise` in `{0.05, 0.1, 0.2}` for diversity), remaining individuals from `random_solution(problem, seed_i)`.
- `constructive_fraction >= 0.5` is the PRD requirement. Default `0.5`.
- All per-individual seeds are drawn from `streams["init"]`, so the population is a pure function of `(problem, seed, params)`.

### 5.3 Targets

- `constructive_solution` on `data/base` builds in under **0.25 s** (vectorised scoring is what makes this possible; a per-placement Python loop with `clash_count_for` would not).
- Log mean/min HV of constructive vs. random individuals in `SolveResult.extra["init_stats"]`.

---

## 6. GA Operators (`timetabler/solvers/ga_operators.py`)

A **chromosome is a `Solution`**: gene `i` is `placements[i]` for `problem.events[i]`. Every gene is always inside its event's domain, so children can only violate the *counted* constraints (H1, H2, H4, H10).

### 6.1 Selection

```python
def tournament_select(costs: np.ndarray, k: int, rng) -> int
def roulette_select(costs: np.ndarray, rng) -> int
def pick_parents(costs, params, rng) -> tuple[int, int]       # two distinct indices when pop >= 2
def elite_indices(costs: np.ndarray, elite_count: int) -> list[int]
```

- **Tournament (default):** draw `k` individuals uniformly with replacement, return the lowest cost; ties break by lower index. Tournament depends only on cost **ranking**, so the PRD's fitness `1/(1+Cost)` does not change its behaviour; the transform is used only by roulette.
- **Roulette (ablation):** probability proportional to `1 / (1 + cost)`. Expected and worth reporting: because `W_H = 1000`, roulette applies almost no pressure among individuals that share the same HV, and strong pressure only across HV levels.
- **Elitism:** `elite_count = ceil(elite_frac * population)` when `elite_frac > 0` (default `0.05` -> 5 of 100), else `0`. Elites are copied **unchanged** (same placements, same cache) into the next generation.
- The best-so-far individual is tracked separately and is never lost even if `elite_frac = 0`.

### 6.2 Crossover (applied with probability `p_c`, default 0.8)

Each crossover produces **two** children (roles swapped). With probability `1 - p_c`, children are clones of the parents. When applied, choose operator (1) with probability `crossover_mix` (default `0.5`), else (2):

1. **Section-block crossover:** choose a random non-empty, proper subset `S` of sections (each section included with probability 0.5; redraw if empty or full). An event takes its gene from **parent B** iff **any** of its `section_ids` is in `S`, else from parent A. Rationale: a section's whole weekly pattern (gaps, back-to-back runs, room changes: S1, S2, S5) stays intact, and a shared elective moves as one unit with all its sections.
2. **Uniform event crossover:** each gene independently from parent A or B with probability 0.5.

Child genes are copied from a parent for the same event, so they are always in-domain (tested).

### 6.3 Mutation (per gene, probability `p_m`, default 0.02)

For each event index selected with probability `p_m`, choose a kind by `mutation_mix` and apply it through Spec 2's `sample_legal_move` + `apply_move_inplace`. **No legality logic is duplicated.**

| Kind | Spec 2 move | Default weight |
| :--- | :--- | :--- |
| change start slot | `relocate` (keep room if legal, else random legal room) | 0.40 |
| change room only | `room` | 0.15 |
| move to another day | `day` | 0.15 |
| swap slots of two events | `swap` | 0.20 |
| swap two lab blocks | `lab_swap` | 0.10 |

- If a sampled kind is impossible for the event (for example `lab_swap` on a theory event), fall back to `relocate` (never skip silently, never loop forever).
- A mutation that returns no legal move after the Spec 2 attempt bound is counted in `operator_stats["mutation_failed"]`.
- **Adaptive option** (`adaptive_mutation`, default `False`): if `diversity < diversity_threshold` (default `0.02`), use `p_m_eff = min(p_m * 3, 0.2)` for that generation; otherwise `p_m`. The effective `p_m` is logged in `extra`.

### 6.4 Repair (bounded min-conflicts, Lamarckian)

Applied to a configurable fraction `repair_fraction` (default **0.5**, decision A1 below) of children **after** crossover and mutation, only if the child has `HV > 0`.

```python
def repair(problem, ctx, solution, occ, max_steps: int, rng, counter) -> RepairStats
```

For up to `repair_steps` (default 20) steps while `HV > 0`:
1. `E = conflict_events(problem, solution)` (sorted); pick one event uniformly with the repair stream.
2. `scores = vector_clash_counts(ctx, occ, e, exclude_current=current)`; combine with `dom_static` as the tie-breaker: `key = hard_weight * clash + dom_static`.
3. Pick the placement with the minimum key (ties broken by the repair rng). If it equals the current placement, count the step and try another event next step.
4. Apply a `relocate` in place (counts as one `delta_evaluation`), update `occ`, and re-read `current_cost`.

Guarantees (tested): repair **never increases** HV; uses at most `repair_steps` moves; is deterministic given its stream. If repair fails, the child keeps its `W_H` penalty and enters the population anyway (**penalty fallback**; discarding children would collapse the population).

`RepairStats`: `steps`, `moves`, `hv_before`, `hv_after`.

### 6.5 Diversity (exact, O(pop x |E|))

Mean normalised pairwise Hamming distance, computed with allele counts instead of an O(pop²) double loop. For each gene, encode `allele = start * num_rooms + room_idx`; with `n` individuals and counts `c_a`, the probability two distinct individuals differ at that gene is `(n² - sum_a c_a²) / (n (n - 1))`; the diversity is the mean over genes. Range `[0, 1]`; `0` for identical populations. Tested against a brute-force pairwise computation on small populations.

---

## 7. GA Driver (`timetabler/solvers/ga.py`)

### 7.1 Public API

```python
DEFAULT_PARAMS: dict[str, Any]
def resolve_params(params: dict[str, Any] | None) -> dict[str, Any]
    # fills defaults, validates ranges, REJECTS unknown keys (ValueError listing them)

def solve(problem: Problem, params: dict[str, Any], seed: int,
          callback: Callable[[ProgressEvent], bool] | None = None) -> SolveResult   # frozen shared signature

def solve_from(problem, params, seed, callback=None, *,
               initial_population: Sequence[Solution] | None = None) -> SolveResult
    # warm start for Spec 5 / GUI; `solve` is `solve_from(..., initial_population=None)`
```

Unknown keys must raise: a misspelled `p_mutaton` silently falling back to the default would corrupt an entire experiment sweep.

### 7.2 Parameters (defaults from PRD §4.5; all JSON-serialisable)

| Key | Default | Range / meaning |
| :--- | :--- | :--- |
| `population` | `100` | `>= 4` |
| `generations` | `500` | cap, `>= 1` |
| `p_c` | `0.8` | `[0, 1]` |
| `p_m` | `0.02` | `[0, 1]` per gene |
| `elite_frac` | `0.05` | `[0, 0.5]`; `0` = elitism off |
| `selection` | `"tournament"` | `"tournament"` or `"roulette"` |
| `tournament_k` | `3` | `>= 2` |
| `crossover_mix` | `0.5` | probability of section-block vs uniform |
| `mutation_mix` | table in 6.3 | non-negative weights, at least one positive |
| `adaptive_mutation` | `False` | see 6.3 |
| `diversity_threshold` | `0.02` | `[0, 1]` |
| `repair_steps` | `20` | `>= 0` |
| `repair_fraction` | `0.5` | `[0, 1]`; `0` = repair off |
| `constructive_fraction` | `0.5` | `[0, 1]` (PRD: at least 0.5 by default) |
| `constructive_rcl` | `3` | base RCL size (see 5.2) |
| `time_budget_s` | `None` | wall-clock cap |
| `max_evaluations` | `None` | evaluation cap (counting rule 4.2) |
| `stagnation_generations` | `100` | stop after N generations without best-cost improvement |
| `callback_every` | `1` | emit a `ProgressEvent` every N generations |

### 7.3 Algorithm

```text
streams = make_streams(seed); ctx = build_context(problem); counter = EvalCounter(); budget = Budget(...)
population = initial_population(...) or initial_population given to solve_from (padded/truncated to `population`)
evaluate each individual (cache build + current_cost); track best-so-far and first-feasible
log generation 0
for g in 1..generations:
    elites = copy of top elite_count individuals (unchanged)
    children = []
    while len(elites) + len(children) < population:
        p1, p2 = pick_parents(costs, ...)
        c1, c2 = crossover(p1, p2) or clones
        for child in (c1, c2):
            build cache/occupancy (1 full evaluation)
            mutate(child)           # in-place moves, delta counted
            if rand < repair_fraction and child.hv > 0: repair(child)
            record cost; update best-so-far / first-feasible
            check budget after EVERY counted evaluation -> may stop mid-generation
    population = elites + children[:population - len(elites)]
    log generation g; emit ProgressEvent every callback_every; callback False -> stop
    stop conditions: max_generations | time_budget | max_evaluations | stagnation | callback_stop
final: best = best-so-far; recompute evaluate(problem, best) from scratch; verify(problem, best);
       if evaluate.hard_violations != verification.hard_violations (for a domain-legal solution): raise AssertionError
```

Rules:
- The GA **continues after finding a feasible solution** to improve soft cost, until a stop condition fires. Stagnation counts generations without a strict improvement of best-so-far cost.
- When a budget fires mid-generation, the partially built generation is discarded for logging purposes but the best-so-far is preserved; a final history row is always written at the stop.
- **Callback:** only a return value that `is False` stops the run (`None` is treated as "continue"). Exceptions raised by the callback propagate; they are not swallowed.
- **Determinism (ENG-2):** identical `(problem, params, seed)` with **no wall-clock budget** produces identical best placements, history and evaluation counts. Iteration order is always by sorted index (never by `set` order). Runs stopped by `time_budget_s` are flagged `deterministic=False`; `evals_to_first_feasible` is the reproducible twin of `time_to_first_feasible_s`.
- **Operator statistics** in `extra["operator_stats"]`: `crossovers_applied` (by operator), `mutations_applied` (by kind), `mutation_failed`, `repairs_attempted`, `repairs_succeeded`, `repair_moves`, `children_feasible_after_repair`. These let Spec 7 interpret E5 ablations instead of guessing.
- **Timing breakdown** in `extra["timing"]`: seconds spent in init, selection, crossover, cache build, mutation, repair, bookkeeping. Timing never feeds back into decisions.

### 7.4 Realistic compute budget (read before choosing defaults)

Spec 2's measured `evaluate` is about 5.8 ms on `data/base`. A generation with `population = 100` needs about 95 children, each costing roughly one cache build plus a handful of in-place moves, so expect **about 0.6–1.0 s per generation**. In a 60 s budget that is roughly **60–100 generations, not 500**. Therefore:

- `generations = 500` is a **cap**; in practice `time_budget_s` or `max_evaluations` ends most runs.
- For the fair-comparison experiments, prefer **`max_evaluations`** (deterministic) as the primary equal-budget mode, and wall-clock as the secondary mode.
- **Profiling task (acceptance criterion 9):** report generations reached in 60 s on base for `population` in `{50, 100}`. If `population = 100` reaches fewer than about 100 generations, it is acceptable to lower the **default** `population` (record the decision and the measured numbers in `docs/decisions.md`; PRD's 100 is a default, not a requirement).
- If profiling shows cache builds dominate and crossover children differ from one parent in at most about 10% of genes, an optional optimisation is allowed: clone the parent's cache and apply the differing genes as in-place `relocate` moves. It must produce a cache identical to a fresh build (reuse Spec 2's cache-equality test).

---

## 8. Design Rationale (the "why", for the report's design-justification marks and the viva)

| Decision | Why |
| :--- | :--- |
| Hard rules by construction + penalty for H1/H2/H4 | Domains remove most hard rules for free; outright rejection of infeasible children would starve a population that is mostly near-feasible |
| `W_H = 1000` in the cost | One hard violation is always worse than any soft gain, so selection is effectively lexicographic: feasibility first, then soft quality |
| Section-block crossover | Preserves each section's whole week (gaps, runs, room changes), the structure S1/S2/S5 care about; uniform crossover alone destroys it |
| Constructive seeding (>= 50%) | Random timetables start with hundreds of clashes; constructive individuals start near feasibility and make the search about quality, not just survival |
| Lamarckian bounded repair | Children inherit the repaired genes; bounded steps keep generations cheap; a partial fraction preserves diversity |
| Penalty fallback instead of discarding | Keeps population size and diversity when repair fails |
| Independent seed streams | Makes one-factor-at-a-time sensitivity runs genuinely one-factor |
| Final `verify()` from scratch | A reported "feasible" result never relies on incremental state |

---

## 9. Tests (`tests/test_solvers.py`, extensions to `tests/test_no_global_random.py`, `pytest.ini`)

Use Spec 2's `tiny_dataset` and the session-scoped base problems. Register `slow` in `pytest.ini` (`markers = slow: long-running solver integration tests`).

1. **Params:** `resolve_params(None)` equals `DEFAULT_PARAMS` and contains every key in 7.2; unknown key raises `ValueError` naming it; out-of-range values raise; `mutation_mix` with all zeros raises.
2. **Separable terms (Spec 2 addition):** sum of `separable_soft_raw` over events equals `evaluate` raw values for `S3, S7, S8, S9, S11` on 200 random solutions; `current_cost` equals `evaluate`.
3. **Context:** `dom_static` matches the weighted separable cost per placement; `vector_clash_counts` equals `clash_count_for` for every placement of sampled events on random solutions.
4. **Constructive:** every placement is in-domain; same seed gives identical output, different seeds differ; `greedy_solution` is seed-independent; `rcl_size=1, order_noise=0` equals `greedy_solution`; on `data/base` the constructive solution has strictly lower mean HV than a random solution over 20 seeds (sanity check that the heuristic helps); builds in under 0.25 s on base (warn if slower on CI, fail above 1 s).
5. **Initial population:** `ceil(constructive_fraction * size)` constructive individuals; fully reproducible from the seed; warm-start individuals from `solve_from` are used first and padded/truncated correctly.
6. **Selection:** tournament returns the minimum-cost contestant (hand-built costs, fixed rng); ties resolve by lower index; roulette favours lower cost statistically over 10,000 draws; `elite_indices` returns the exact `ceil(0.05 * n)` best; elites are unchanged in the next generation.
7. **Crossover:** every child gene is in-domain and equals one of the parents' genes for that event; `p_c = 0` gives clones; section-block on `tiny_dataset` takes all single-section events of the chosen sections from parent B and all others from A; a shared elective follows the "any section in `S`" rule; both operators are exercised by `crossover_mix` in `{0, 1}`.
8. **Mutation:** `p_m = 0` leaves the child identical and counts zero mutations; all mutated children are domain-legal; zero-weight kinds are never used; the fallback path works on a dataset slice with no 3-slot labs; the cache after mutation equals a fresh rebuild.
9. **Repair:** on a hand-built clash, repair removes it within `repair_steps`; HV never increases over 200 random children; moves used `<= repair_steps`; `repair_fraction = 0` records zero repair attempts in a full run; deterministic given the repair stream.
10. **Diversity:** closed-form value equals brute-force pairwise Hamming on random small populations; identical population gives `0.0`; fully distinct populations give a value in `(0, 1]`.
11. **Determinism (ENG-2):** two runs with the same seed and `generations=15`, `population=20` give identical best placements, identical history rows, identical evaluation counts; different seeds give different histories; a run stopped by `time_budget_s` has `deterministic=False`.
12. **Stop reasons:** each of `max_generations`, `time_budget`, `max_evaluations`, `stagnation`, `callback_stop` is triggered by a crafted run and reported correctly; `max_evaluations=N` stops with `evaluations == N` exactly; a callback returning `None` does not stop the run; a callback raising propagates the exception.
13. **Result schema (ENG-1):** all `SolveResult` fields present and typed; `best_cost.total` equals a fresh `evaluate` on `best_solution`; `feasible == verification.is_feasible`; `evaluations == full + delta`; best-so-far cost in `history` is non-increasing; history has at most 2000 rows, always includes the first row and the last row; `params` equals `resolve_params(params)` and is `json.dumps`-able; `to_dict()` has no placements.
14. **Ablation switches:** `elite_frac = 0` keeps best-so-far but copies zero elites; `selection = "roulette"` runs; `adaptive_mutation = True` raises the effective `p_m` when diversity is forced below the threshold (use a degenerate population fixture).
15. **Tiny dataset end-to-end:** GA reaches `HV == 0` on `tiny_dataset` within a few generations and the result passes `verify`.
16. **Base integration (`@pytest.mark.slow`):** seed 0, `max_evaluations` such that runtime is about 60 s: the result passes `verify`; record whether `HV == 0` (the unit test asserts only schema and verifier agreement, so a slow CI machine cannot cause a false failure); print generations reached and operator stats.
17. **Static checks:** extend `test_no_global_random.py` and `test_no_forbidden_imports.py` to cover `timetabler/solvers/`. `solvers/` may import from `timetabler.model` and `timetabler.constraints` only through their public `__init__` exports.

---

## 10. Acceptance Criteria

1. `solve(problem, params, seed, callback)` has exactly the frozen shared signature and returns the `SolveResult` defined in Section 4.1; `common.py` types are importable by Spec 4 unchanged.
2. Unknown or out-of-range parameters raise; resolved parameters are stored in the result.
3. Identical `(problem, params, seed)` without a wall-clock budget is bit-for-bit reproducible (placements, history, evaluation counts).
4. All five stop reasons are implemented, reported, and tested; callback `False` returns the best-so-far gracefully; `max_evaluations` is exact.
5. Children are always domain-legal; repair never increases HV and is bounded by `repair_steps`; elites are preserved unchanged; best-so-far is monotone.
6. The final `best_solution` is re-evaluated from scratch and verified; `evaluate` and `verify` agree on its hard-violation count or the solver raises.
7. Constructive heuristic: domain-legal, seed-reproducible, beats random on mean HV, under 0.25 s on `data/base`.
8. `vector_clash_counts` agrees with Spec 2's `clash_count_for` on every placement tested; `separable_soft_raw` sums to `evaluate` for S3/S7/S8/S9/S11.
9. **Profiling report** (printed, and recorded in `docs/decisions.md`): generations reached in 60 s on `data/base` for `population` 50 and 100, per-phase timing, and the measured HV after constructive seeding. Default `population` is adjusted only if justified by those numbers.
10. **Feasibility target** (PRD §1.5, reported, not a unit-test gate): HV = 0 on `data/base` in at least 9 of 10 seeds (0–9) within the 60 s budget. If lower, deliver the operator statistics and a tuning note instead of hiding it.
11. `pytest` passes the full suite (Specs 1–2 tests plus `tests/test_solvers.py`; the `slow` test may be excluded by default with `-m "not slow"`).
12. Every public function has a docstring explaining **why** the design choice was made (viva readiness).

---

## 11. Suggested Implementation Order

1. Spec 2 additions (`current_cost`, `separable_soft_raw`, `Solution.from_placements`) with test 2.
2. `common.py`: types, `EvalCounter`, `Budget`, `make_streams`, `history_sample`.
3. `build_context`, `LightOccupancy`, `vector_clash_counts` with test 3 (this is the performance foundation).
4. `constructive.py` with tests 4 and 5; print the HV after construction on base and the build time.
5. `ga_operators.py`: selection and elitism (6), crossover (7), mutation (8), repair (9), diversity (10), each tested before the next.
6. `ga.py`: `resolve_params` (1), the generation loop, stop reasons (12), result assembly (13), determinism (11), tiny-dataset end-to-end (15).
7. Profiling and the base integration run (16); record numbers (criterion 9); ablation switches (14).
8. Run the 10-seed feasibility check (criterion 10); update `README.md` and `CONTEXT.md` §8 with the GA interface notes and the decisions A1–A3.

---

## 12. Decisions Made in This Spec (reversible; log in `docs/decisions.md`)

| # | Decision | Default | Why / how to change |
| :--- | :--- | :--- | :--- |
| A1 | Fraction of children repaired | `repair_fraction = 0.5` | PRD says "configurable fraction" without a value; E5 sweeps repair on/off (`0` vs default) |
| A2 | Mutation operator weights | 0.40 / 0.15 / 0.15 / 0.20 / 0.10 | PRD lists operators without weights; tunable via `mutation_mix` |
| A3 | Crossover operator split | `crossover_mix = 0.5` (equal probability, as PRD) | Ablation: `0` (uniform only) vs `1` (section-block only) |
| A4 | Warm start API | `solve_from(..., initial_population=...)` keeps `solve` signature frozen | Spec 5 fallback and GUI "continue from this timetable" use it |
| A5 | Equal-budget primary mode | `max_evaluations` (deterministic); wall-clock secondary | Matches PRD §6.1; time-limited runs are flagged non-deterministic |

---

## 13. Handoff Notes for Specs 4–7

- **Spec 4 (SA):** import `ProgressEvent`, `SolveResult`, `StopReason`, `EvalCounter`, `Budget`, `make_streams`, `history_sample`, `SolverContext`, and `constructive_solution` from `timetabler.solvers`; add SA-specific stream names and history columns (Section 4.5). Initial state: `constructive_solution(problem, seed)`. The inner loop uses `sample_legal_move` -> `delta_total` -> `apply_move_inplace` and counts one `delta_evaluation` per `delta_total` call.
- **Spec 5 (Repair):** Level 3's restricted search reuses SA's operators; the "full re-solve from the current timetable" fallback calls `ga.solve_from(..., initial_population=[current_solution])` or the SA equivalent. The perturbation term stays in Spec 5, not in `evaluate`.
- **Spec 6 (GUI):** the Stop button works through the callback returning `False`; the live chart reads `ProgressEvent`; parameter panels are generated from `DEFAULT_PARAMS` and the ranges in 7.2; after a run, show `verification` before any "Verified" badge.
- **Spec 7 (Experiments):** E5 GA ablations map to parameters: population, `p_m`, `p_c`, repair on/off (`repair_fraction`), elitism on/off (`elite_frac`), selection type, `crossover_mix`, `adaptive_mutation`. E1–E4 use `max_evaluations` for the equal-evaluation comparison and `time_budget_s` for the equal-time comparison. `operator_stats` and `timing` feed the discussion section. Use `evals_to_first_feasible` (deterministic) alongside time-to-first-feasible in E3.

---

## 14. Known Risks

| Risk | Why it matters | Mitigation in this spec |
| :--- | :--- | :--- |
| Generations are slow (about 0.6–1.0 s each at population 100) | Only about 60–100 generations fit in a 60 s budget; PRD's 500 is unreachable | Section 7.4: caps, `max_evaluations` mode, profiling task, allowed optimisation, adjustable default population |
| Wall-clock stops are non-deterministic | Breaks reproducibility of equal-time experiments | `deterministic` flag, `evals_to_first_feasible`, equal-evaluation mode as the primary comparison |
| Premature convergence (elitism + Lamarckian repair + tournament) | Population collapses to near-clones, soft cost stalls | Exact diversity logged every generation, adaptive mutation option, partial `repair_fraction`, stagnation stop |
| `W_H = 1000` dominates roulette and tournament among feasible individuals | Soft-cost improvements get little selection pressure | Tournament is rank-based (unaffected by scale); roulette scale effect documented as an ablation finding |
| Constructive heuristic too greedy | Seeded individuals cluster and reduce diversity | RCL randomness, order noise, mix with random individuals, diversity monitoring |
| Vectorised helpers drift from Spec 2 semantics | Silent disagreement between the repair/constructive scoring and the true cost | Tests 2 and 3 cross-check every placement against Spec 2's reference functions |
