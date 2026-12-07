# Spec 4: Simulated Annealing Solver, Cooling Schedules & Calibration

- **Module Paths:** `timetabler/solvers/` (`sa_schedule.py`, `sa_moves.py`, `sa.py`; reuses `common.py` and `constructive.py` from Spec 3)
- **Target Timeline:** Week 2, Days 8–11 (can start as soon as Spec 3 is merged)
- **Depends on:** Spec 1 (`Dataset`), Spec 2 (`Problem`, `Solution`, `Move`, `delta_total`, `apply_move_inplace`, `sample_legal_move`, `conflict_events`, `current_cost`, `evaluate`, `verify`), Spec 3 (`SolveResult`, `ProgressEvent`, `StopReason`, `EvalCounter`, `Budget`, `make_streams`, `history_sample`, `constructive_solution`)
- **Dependencies:** `numpy>=1.24`, `pytest` (Zero forbidden solver libraries)
- **Consumed by:** Spec 5 (Repair, Level 3 restricted search), Spec 6 (GUI), Spec 7 (Experiments E1–E8)

---

## 1. Objective & Scope

Implement **Simulated Annealing** exactly as in PRD §4.6, on the same `Problem`, `Solution`, evaluator and result schema as the GA, so the two algorithms can be compared fairly:

1. **State:** one `Solution` plus Spec 2's incrementally maintained cache. A move is scored with `delta_total` and applied in place only if accepted.
2. **Initial state:** `constructive_solution(problem, seed)` from Spec 3 (reproducible by seed).
3. **Neighbourhood:** the five Spec 2 moves (N1 relocate, N2 swap, N3 room-only, N4 day move, N5 lab swap) with configurable probabilities.
4. **Move-selection bias:** with probability `q` pick the event from the current conflict set.
5. **Acceptance:** Metropolis, `accept if Δ ≤ 0, else with probability exp(-Δ/T)`.
6. **Cooling:** geometric (PRD) **and** a budget-driven exponential schedule (needed in practice, see §5), automatic `T_0` calibration, `T_min`, moves per temperature, reheating, stagnation.
7. **Driver:** `solve(problem, params, seed, callback) -> SolveResult` with the **same frozen signature and result schema as the GA**, plus `solve_from(...)` for warm starts and restricted (locked-event) search used by Spec 5.

**Non-goals:** repair tiers for disruptions (Spec 5), GUI (Spec 6), experiment orchestration and statistics (Spec 7). SA does not invent new move kinds or constraint logic; it only calls Spec 2/3 primitives.

**Fairness principle (same as Spec 3):** any advantage SA has over the GA must come from its search logic. Evaluation counting, budgets, seed streams, history and the final verification all use the shared infrastructure.

---

## 2. File Structure

```text
timetabler/solvers/
├── __init__.py          # (extend) export sa module: solve_sa alias, SA DEFAULT_PARAMS accessible as sa.DEFAULT_PARAMS
├── sa_schedule.py       # Temperature schedules (geometric, budget-driven, reheating) + T_0 calibration
├── sa_moves.py          # MoveSelector: move mix, conflict-biased event choice, conflict-set cache
└── sa.py                # DEFAULT_PARAMS, resolve_params(), solve(), solve_from()

tests/
├── test_sa.py                   # SA unit + integration tests (shared fixtures from conftest.py)
└── test_no_global_random.py     # (existing) already scans timetabler/solvers/
scripts/
└── profile_sa.py                # criterion 8/9 profiling: throughput, acceptance trajectory, calibration, 10-seed feasibility
docs/decisions.md                # append decisions B1–B7
```

---

## 3. Required Additions to Earlier Specs (small, additive)

1. **`make_streams(seed, names=None)`** (Spec 3, `common.py`): `names` defaults to the GA's five streams. SA calls `make_streams(seed, ("init", "moves", "accept", "calibration"))`. Each name gets an independent `SeedSequence` child, so changing one concern (for example the move mix) never shifts another (for example the Metropolis draws).
2. **`sample_legal_move(..., allowed: frozenset[int] | None = None)`** (Spec 2, `constraints/moves.py`): when `allowed` is given, the sampled event **and** any swap partner must have their index in `allowed`; otherwise the function resamples (bounded attempts) or returns `None`. `allowed=None` keeps current behaviour. This is what lets Spec 5 lock events during repair without a second move implementation.
3. **`SolveResult.extra`** (Spec 3 type, no schema change): SA fills the keys listed in §9.

Test (in `test_sa.py`): with `allowed` set to a random half of the events, 2,000 sampled moves never touch an event outside the set (including swap partners); with `allowed=None` the sampled distribution is unchanged for a fixed rng.

---

## 4. Parameters & Public API (`timetabler/solvers/sa.py`)

```python
DEFAULT_PARAMS: dict[str, Any]
def resolve_params(params: dict[str, Any] | None) -> dict[str, Any]
    # fills defaults, validates ranges, REJECTS unknown keys (ValueError listing them)

def solve(problem: Problem, params: dict[str, Any], seed: int,
          callback: Callable[[ProgressEvent], bool] | None = None) -> SolveResult   # frozen shared signature

def solve_from(problem, params, seed, callback=None, *,
               initial_solution: Solution | None = None,
               movable_events: Sequence[int] | None = None) -> SolveResult
    # warm start and locked events (Spec 5); `solve` is solve_from(..., None, None)
```

Unknown keys raise for the same reason as in the GA: a misspelled `alhpa` silently falling back to the default would corrupt a whole experiment sweep.

### 4.1 Parameters (all JSON-serialisable)

| Key | Default | Range / meaning |
| :--- | :--- | :--- |
| `cooling` | `"budget"` | `"budget"` (exponential, finishes exactly at the budget) or `"geometric"` (PRD: `T <- alpha * T` per temperature step) |
| `alpha` | `0.999` | `(0, 1)`; used only when `cooling="geometric"` (E5 sweeps `{0.99, 0.995, 0.999, 0.9995}`) |
| `t0` | `None` | `None` = auto-calibrate; otherwise a positive float |
| `t0_accept` | `0.8` | target initial acceptance of sampled worsening moves, `(0, 1)` |
| `calibration_moves` | `500` | proposals sampled from the initial state, `>= 50` |
| `t_min_ratio` | `1e-3` | `T_min = t_min_ratio * T_0`, `(0, 1)` |
| `t_min` | `None` | absolute override of `T_min` |
| `moves_per_temp_factor` | `1.0` | `c` in `L = max(20, round(c * num_events))` moves per temperature step |
| `move_mix` | `relocate 0.40, swap 0.25, room 0.15, day 0.10, lab_swap 0.10` | non-negative, at least one positive (PRD default 0.4/0.25/0.15/0.1/0.1) |
| `conflict_bias_q` | `0.5` | `[0, 1]`; probability of picking the event from the conflict set |
| `reheat_patience` | `40` | `M`: temperature steps without best-cost improvement before a reheat |
| `reheat_beta` | `0.3` | reheat to `beta * T_0`, `(0, 1]` |
| `max_reheats` | `2` | `R >= 0`; `0` = reheating off |
| `reheat_until` | `0.8` | no reheat once progress (§5.3) is at or beyond this fraction |
| `stagnation_steps` | `80` | temperature steps without best-cost improvement before stopping; `None` disables |
| `stagnation_min_progress` | `0.5` | stagnation is only evaluated at or after this progress fraction |
| `max_evaluations` | `60000` | evaluation cap (counting rule §8); placeholder until profiling (decision B7) |
| `max_iterations` | `None` | cap on proposed moves |
| `time_budget_s` | `None` | wall-clock cap |
| `constructive_rcl` | `3` | RCL size passed to `constructive_solution` |
| `order_noise` | `0.1` | order jitter passed to `constructive_solution` |
| `proposal_attempts` | `20` | attempts to obtain a legal move before the iteration is skipped |
| `callback_every` | `500` | emit a `ProgressEvent` every N iterations (and at iteration 0) |

Validation extras: `cooling="budget"` needs at least one of `max_evaluations`, `max_iterations`, `time_budget_s` (the default `max_evaluations` satisfies this; a caller who sets it to `None` without another budget gets a `ValueError`). `t0` and `t_min` must satisfy `t_min < t0` when both are given.

---

## 5. Temperature Schedules & Calibration (`timetabler/solvers/sa_schedule.py`)

### 5.1 Why a budget-driven schedule exists (decision B1)

The PRD default is geometric cooling with `alpha = 0.999` and `L = c * |E|` moves per temperature. From `T_0` to `T_min = 1e-3 * T_0` that is `ln(1000) / 0.001 ~= 6,900` temperature steps, about **1.7 million moves** at `L = 255`, or well over 20 minutes at roughly 0.7 ms per move, while the experiments use about 60 s (about 60,000–100,000 moves). A geometric run with `alpha = 0.999` would therefore still be hot when the budget ends and would be unfairly handicapped against the GA.

So:
- `cooling="budget"` (default) spreads the cooling over the available budget and always ends at `T_min`.
- `cooling="geometric"` stays available and unchanged (PRD behaviour). Under a budget it simply ends wherever the temperature has reached; `extra["final_temperature"]` records that. The E5 `alpha` sweep is run in this mode and its interpretation must say so.

### 5.2 Schedule classes (pure, unit-testable, no solver state)

```python
class GeometricSchedule:
    def __init__(self, t0: float, t_min: float, alpha: float): ...
    def next_temperature(self, current: float) -> float          # current * alpha
    def floor_reached(self, temperature: float) -> bool           # temperature < t_min

class BudgetSchedule:
    def __init__(self, t0: float, t_min: float): ...
    def temperature(self, progress: float) -> float
    def reheat(self, progress: float, t_start: float) -> None     # re-base the segment
```

**Budget schedule (exponential in progress).** Cooling is organised in *segments* `(t_start, f_start)`, initially `(T_0, 0)`:

```text
T(f) = t_start * (T_min / t_start) ^ ((f - f_start) / (1 - f_start)),   f_start <= f <= 1
```

so `T(f_start) = t_start` and `T(1) = T_min`. A reheat at progress `f_0` starts a new segment `(beta * T_0, f_0)`, so the run still ends exactly at `T_min` when the budget is used up. Temperature is updated at temperature-step boundaries (every `L` moves) and is constant within a step.

### 5.3 Progress fraction `f in [0, 1]`

Used by the budget schedule, `reheat_until`, and `stagnation_min_progress`:

- `max_evaluations` set: `f = evaluations / max_evaluations` (**deterministic**).
- else `max_iterations` set: `f = iterations / max_iterations` (deterministic).
- else `time_budget_s` set: `f = elapsed_s / time_budget_s` (**non-deterministic**; the result is flagged `deterministic=False`).
- geometric mode with no budget: `f = ln(T_0 / T) / ln(T_0 / T_min)`.

Priority is evaluations, then iterations, then time, so a deterministic cap always drives the schedule when present. A `time_budget_s` given alongside `max_evaluations` is a safety cap only; if it never fires, the run stays deterministic.

### 5.4 `T_0` calibration (decision B2)

```python
def calibrate_t0(problem, solution, rng, counter, *, n_moves: int, target_accept: float, move_sampler) -> CalibrationResult
```

1. From the **initial** state, sample `n_moves` legal moves (using the same `MoveSelector` and move mix as the run) and compute each `delta_total` **without applying** it. Every `delta_total` call counts as one `delta_evaluation` (calibration is not free in the budget).
2. Keep **worsening soft moves**: `d_total > 0` and `d_hv <= 0`. Moves with `d_hv > 0` are excluded: their delta is about `W_H = 1000`, and calibrating on them would push `T_0` to the thousands and turn the soft landscape into a random walk. Hard violations are handled by `W_H` itself, not by temperature.
3. If fewer than 20 such moves exist, fall back to all worsening moves with `d_total < W_H / 2`.
4. Solve for `T_0` by **bisection** on `f(T) = mean(exp(-d_i / T))` so that `f(T_0) = target_accept` (default 0.8). `f` is monotone increasing in `T`; bracket by doubling, 60 bisection iterations, tolerance `1e-6`.
5. If no worsening moves are found at all, use the fallback `T_0 = 0.05` and record `fallback=True`.

```python
@dataclass(frozen=True)
class CalibrationResult:
    t0: float
    n_sampled: int
    n_worsening_used: int
    mean_worsening_delta: float
    achieved_accept: float
    fallback: bool
```

Stored in `SolveResult.extra["calibration"]`. If the caller passes `t0`, calibration is skipped (and its evaluations are not spent).

---

## 6. Move Selection (`timetabler/solvers/sa_moves.py`)

```python
class MoveSelector:
    def __init__(self, problem, move_mix, conflict_bias_q, proposal_attempts, movable: frozenset[int] | None): ...
    def propose(self, problem, solution, conflict_set: Sequence[int], rng) -> Move | None
```

Per proposal:
1. Draw `u` from the `moves` stream. If `conflict_set` is non-empty and `u < q`, pick the event uniformly from `conflict_set` (restricted to `movable` when given); otherwise pick uniformly from all (movable) events.
2. Choose a move kind by `move_mix` (zero-weight kinds are never chosen). If the kind is impossible for the event (for example `lab_swap` on a theory event), fall back to `relocate`; never skip silently.
3. Call Spec 2's `sample_legal_move(problem, solution, rng, kind, event_idx, allowed=movable)`; retry up to `proposal_attempts` times. Return `None` if no legal move is found (the iteration is skipped, counted in `move_stats["proposal_failed"]`, and **no evaluation is counted**).

**Conflict-set maintenance.** `conflict_set = conflict_events(problem, solution)` (Spec 3's fast version, about 0.75 ms) is recomputed **only after an accepted move and only while `HV > 0`**. Rejected moves never change the state, and once `HV == 0` the set is empty and no recomputation is needed. If the cache is ever used while stale the bias would silently misdirect the search, so a debug flag `_debug_check_conflicts=True` recomputes and asserts equality at every iteration (used in tests).

---

## 7. SA Driver (`timetabler/solvers/sa.py`)

### 7.1 Algorithm

```text
streams = make_streams(seed, ("init", "moves", "accept", "calibration")); ctx = build_context(problem)
counter = EvalCounter(); budget = Budget(time_budget_s, max_evaluations, counter)
solution = initial_solution or constructive_solution(problem, seed_from(streams["init"]), rcl, noise)
counter.add_full(); (cost, hv) = current_cost(problem, solution)      # 1 full evaluation
best = snapshot(solution); track first-feasible
T_0 = t0 or calibrate_t0(...); T_min = t_min or t_min_ratio * T_0
schedule = GeometricSchedule(...) or BudgetSchedule(...)
log iteration 0; emit callback(step 0)
L = max(20, round(c * num_events));  T = T_0
loop over temperature steps:
    steps_since_improvement, accepted_in_step = ...
    for _ in range(L):
        stop = budget.exhausted() or iteration cap -> break out (reason)
        move = selector.propose(...)            # may be None -> continue
        res = delta_total(problem, solution, move); counter.add_delta(); iteration += 1
        accept = res.d_total <= 1e-12 or accept_stream.random() < exp(-res.d_total / T)
        if accept: apply_move_inplace(...); cost, hv = res.new_total, res.new_hv
                   refresh conflict set if hv > 0
                   if cost < best_cost - 1e-12: best = snapshot(solution)
                   note first feasible when hv becomes 0
        callback every `callback_every` iterations (False -> stop "callback_stop")
    log one history row for the temperature step
    update T: geometric -> T *= alpha (stop "temperature_floor" if T < T_min)
              budget    -> T = schedule.temperature(progress)
    reheat check (§7.2); stagnation check (§7.3)
final: best solution -> evaluate(problem, best) from scratch; verify(problem, best);
       if evaluate.hard_violations != verification.hard_violations (domain-legal solution): raise AssertionError
```

Details that matter for correctness and speed:
- **Metropolis draw rule:** draw from the `accept` stream **only** when `d_total > 0`, so the consumption pattern is fully determined by the sequence of deltas. `exp(-x)` with `x >= 0` cannot overflow.
- **Neutral moves** (`|d_total| <= 1e-12`) are accepted (plateau moves help escape flat regions).
- **No double counting:** one proposed move costs one `delta_evaluation`; the in-place apply after acceptance is not counted again (its extra wall-clock cost is visible in `extra["timing"]`, see §10).
- **Current cost comes from `res.new_total / res.new_hv`**, never from summing deltas, so floating-point error cannot accumulate; Spec 2's periodic resync still applies.
- **Best snapshot is only the placements list** (`list(solution.placements)`); cloning the cache on every improvement would be wasteful. The final from-scratch `evaluate` makes the reported cost independent of incremental state.
- **First feasible:** record `time_to_first_feasible_s` and `evals_to_first_feasible` the first time the current state has `HV == 0` (possibly at the initial state).
- **`iteration`** counts proposed legal moves that were evaluated (`== delta_evaluations` after calibration). Skipped proposals do not advance it.
- **`movable_events`** (warm start / locked events): events outside the set never move, never act as swap partners, and are excluded from the conflict set used for bias. Their placements in the result are bit-identical to the input.

### 7.2 Reheating

Checked at each temperature-step boundary. A reheat happens iff **all** hold:
1. no best-cost improvement for `reheat_patience` consecutive steps,
2. fewer than `max_reheats` reheats used,
3. progress `f < reheat_until`,
4. the current temperature is **below** `reheat_beta * T_0` (a "reheat" must raise the temperature; above that level it would cool, so it is skipped).

A reheat sets `T = reheat_beta * T_0`, resets the no-improvement counter, increments `reheats`, and (budget mode) re-bases the schedule segment as in §5.2. The current solution is kept (not reset to the best).

### 7.3 Termination

First condition to fire wins (priority: deterministic caps before time):

| Reason | Condition |
| :--- | :--- |
| `max_evaluations` | `counter.total >= max_evaluations`, checked **before every proposal**, so the run stops with `evaluations == max_evaluations` exactly |
| `max_iterations` | iteration cap reached |
| `time_budget` | wall-clock cap reached |
| `temperature_floor` | geometric mode only: `T < T_min` after a cooling step |
| `stagnation` | best HV is 0, progress `>= stagnation_min_progress`, reheats exhausted (or off), and no best-cost improvement for `stagnation_steps` steps |
| `callback_stop` | callback returned `False` (only `False`, not `None`; exceptions propagate) |

**Why stagnation is gated (decision B5):** with `HV = 0` reached early, the run may sit at a high temperature where the *best* solution rarely improves for many steps; stopping there would throw away the cooling phase that produces the quality. Gating on progress and on exhausted reheats ensures stagnation means "converged", not "still hot".

In budget mode with an evaluation cap the run normally ends by `max_evaluations`. That is the intended outcome (the schedule reaches `T_min` exactly then).

### 7.4 Determinism (ENG-2)

Identical `(problem, params, seed)` with a **deterministic progress source** (`max_evaluations` or `max_iterations`) and no firing `time_budget_s` produces identical best placements, history (all columns except `elapsed_s`), evaluation counts and `extra` statistics. The result is flagged `deterministic=False` iff the stop reason is `time_budget` **or** the schedule was driven by time (§5.3). `evals_to_first_feasible` is the reproducible twin of `time_to_first_feasible_s`.

---

## 8. Evaluation Counting (same rule as Spec 3, §4.2)

- 1 `full_evaluation` for the initial state (and none other).
- 1 `delta_evaluation` per `delta_total` call, **including calibration proposals**.
- `evaluations = full + delta`.
- The final from-scratch `evaluate` and `verify` are not counted (identical to the GA's final check).

**Honest comparison note (also for the report):** one GA full evaluation costs about 6–7 ms while one SA delta evaluation costs about 0.5 ms, plus the apply cost on acceptance. So "equal evaluations" gives SA far less wall-clock than "equal time" does. Spec 7 must present **equal wall-clock as the headline comparison** and equal evaluations as the secondary view, and must use `extra["eval_time_ms"]` to explain the gap rather than hide it.

---

## 9. Result Schema (shared with GA; SA-specific content)

`SolveResult` is the Spec 3 type, unchanged. SA fills:

- `algorithm = "sa"`, `params` = fully resolved dict, `history` with the **SA columns**:
  `iteration, evaluations, elapsed_s, temperature, current_cost, best_cost, best_hv, best_soft, acceptance_rate`
  One row at iteration 0, one at the end of every temperature step, and one at stop; sampled to at most 2,000 rows by `history_sample` (the first-feasible row is always kept). `acceptance_rate` is the acceptance fraction over the **last temperature step**.
- `ProgressEvent` (`algorithm="sa"`): `step = iteration`, `current_cost` = current state cost, `extra = {"temperature", "acceptance_rate", "reheats", "progress"}`.
- `extra["calibration"]`: the `CalibrationResult` fields, or `{"given": True}` when `t0` was supplied.
- `extra["schedule"]`: `{"mode", "t0", "t_min", "final_temperature", "temperature_steps", "reheats", "moves_per_temp"}`.
- `extra["move_stats"]`: per kind `{proposed, accepted, improving, worsening_accepted}` plus `proposal_failed`, `conflict_biased_picks`, `uniform_picks`.
- `extra["acceptance"]`: `{"overall_rate", "worsening_proposed", "worsening_accepted"}`.
- `extra["timing"]`: seconds in calibration, proposal, delta, apply, conflict refresh, bookkeeping; `extra["eval_time_ms"]`: mean wall-clock per counted evaluation. Timing never feeds back into decisions.
- `extra["init_stats"]`: HV and cost of the initial constructive solution.

---

## 10. Design Rationale (for the report's design-justification marks and the viva)

| Decision | Why |
| :--- | :--- |
| Penalty `W_H = 1000` plus Metropolis | A move that adds one hard violation has `exp(-1000/T) ~ 0`, one that removes one is always accepted: temperature governs soft trade-offs while feasibility is effectively lexicographic, with no extra constraint-handling code |
| Conflict-biased selection (`q = 0.5`) | Uniform moves rarely touch the few clashing events at the start (HV 3–5 among 255 events); biasing toward the conflict set focuses effort on feasibility, while the other half keeps exploring |
| Calibrate `T_0` on soft-worsening moves only | Hard-violation moves have `Δ ~ W_H`; including them would set `T_0` in the thousands and wipe out the soft structure of the cost |
| Budget-driven exponential cooling by default | The PRD's `alpha = 0.999` needs about 1.7M moves; the budget schedule guarantees the run actually cools to `T_min` inside the compute budget, which is what makes SA vs GA a fair comparison |
| Reheating only if it raises T, gated by progress | A "reheat" that lowers T or fires late in the run is pointless; the gating makes reheating a real escape mechanism |
| Stagnation gated by progress and reheats | Prevents stopping while still hot with a mediocre best |
| Best snapshot = placements only, final from-scratch evaluate | Cheap tracking, and the reported result never depends on incremental state |
| Same `SolveResult`, counters, streams and verifier as the GA | Makes the comparison about algorithms, not bookkeeping |

---

## 11. Tests (`tests/test_sa.py`)

Use Spec 2's `tiny_dataset` and the session-scoped base problems; mark the base integration test `@pytest.mark.slow`.

1. **Params:** `resolve_params(None) == DEFAULT_PARAMS` with every key of §4.1; unknown key raises naming it; out-of-range values raise (`alpha` outside `(0,1)`, `conflict_bias_q` outside `[0,1]`, all-zero `move_mix`, `t_min >= t0`); `cooling="budget"` with all budgets `None` raises; `t0=...` skips calibration.
2. **Schedules (pure):** geometric `T_k = T_0 * alpha^k` and `floor_reached`; budget schedule gives `T(0) = T_0`, `T(1) = T_min`, strictly decreasing in between; after a reheat at `f_0`, `T(f_0) = beta * T_0` and `T(1) = T_min`; a second reheat re-bases again; reheat is skipped when `T >= beta * T_0`, when `f >= reheat_until`, and when `reheats == max_reheats`.
3. **Calibration:** on the constructive start of `data/base`, the achieved acceptance on the sampled set equals `t0_accept` within `1e-3` (bisection exactness); moves with `d_hv > 0` are excluded; the fallback paths (few soft-worsening moves; no worsening moves) are exercised on crafted states; same seed gives the same `T_0`; calibration evaluations are counted exactly; `t0` given means zero calibration evaluations.
4. **Metropolis:** `d <= 0` is always accepted with **no** accept-stream draw; for `d > 0` over 20,000 trials at fixed `T` the empirical acceptance is within 2% of `exp(-d/T)`; acceptance-stream consumption equals the number of worsening proposals.
5. **Move selection:** over 10,000 proposals the empirical kind frequencies match `move_mix` within tolerance; zero-weight kinds never appear; with `q = 1` and a non-empty conflict set every selected event is in the set; with `q = 0` selection is uniform; with `HV == 0` (empty set) selection works without error; the `lab_swap` on a theory event fallback to `relocate` works; `_debug_check_conflicts=True` over a full short run never finds a stale conflict set.
6. **Incremental consistency:** in a debug run, after every accepted move the running `(cost, hv)` equals `current_cost` from the cache; every 500 iterations it equals a fresh `evaluate` within `1e-9`; the reported `best_cost` equals a from-scratch `evaluate(best_solution)`.
7. **Determinism:** two runs with the same seed and `max_evaluations=3000` give identical best placements, history columns (excluding `elapsed_s`), evaluation counts and `extra` statistics; different seeds differ; a run whose schedule is time-driven, or that stops by `time_budget`, has `deterministic=False`.
8. **Stop reasons:** `max_evaluations` stops with `evaluations == N` exactly (calibration included); `max_iterations`; `time_budget`; `temperature_floor` (geometric, fast `alpha`, loose `t_min`); `stagnation` (crafted: tiny dataset, `HV == 0` early, gating satisfied); `callback_stop`; a callback returning `None` continues; a callback that raises propagates; stagnation does **not** fire before `stagnation_min_progress` even if the best never improves.
9. **Reheating:** a crafted run with `reheat_patience=2` shows `reheats <= max_reheats`, a temperature jump to about `beta * T_0` in the history at the reheat step, no reheat when `max_reheats=0`, and the schedule still ending at `T_min`.
10. **Result schema parity with the GA:** the dataclass fields of the SA result equal those of the GA result; `evaluations == full + delta`; `feasible == verification.is_feasible`; history `best_cost` is non-increasing; at most 2,000 rows including the first and last; `params` JSON-serialisable; `to_dict()` has no placements; the same callback function works for both algorithms (`ProgressEvent.algorithm` differs).
11. **Warm start and locked events:** `solve_from(initial_solution=...)` starts from that cost (iteration-0 history row); with `movable_events` a random 60% subset, the placements of all other events in the result are identical to the input, and no proposal ever uses a locked event or a locked swap partner (property test over the move log in debug mode).
12. **`allowed` filter (Spec 2 addition):** see §3.
13. **Tiny dataset end-to-end:** SA reaches `HV == 0` within a small budget and the result passes `verify`.
14. **Base integration (`@pytest.mark.slow`):** seed 0, default params with `max_evaluations` calibrated to about 60 s: the result passes `verify`; final soft cost is lower than the constructive start's; print iterations/s, acceptance trajectory, `T_0`, reheats. The unit test asserts schema and verifier agreement only (not `HV == 0`), so a slow CI machine cannot cause a false failure.
15. **Static checks:** `test_no_global_random.py` and `test_no_forbidden_imports.py` already scan `timetabler/solvers/`; confirm `sa*.py` pass without exceptions to the rules; `solvers/` still imports `model`/`constraints` only through their package `__init__`.

---

## 12. Acceptance Criteria

1. `solve(problem, params, seed, callback)` has exactly the frozen shared signature and returns the Spec 3 `SolveResult` with SA content as in §9.
2. Unknown or out-of-range parameters raise; resolved parameters are stored in the result.
3. Deterministic runs (deterministic progress source, no firing wall-clock cap) are bit-for-bit reproducible apart from `elapsed_s`.
4. All six stop reasons are implemented, reported and tested; `max_evaluations` is exact, calibration included.
5. Calibration reaches the target acceptance on its own sample within `1e-3`, excludes hard-violating moves, and is covered by fallback tests.
6. Both schedules behave as specified (§5), including reheating re-basing; the budget schedule always ends at `T_min`.
7. The final `best_solution` is re-evaluated from scratch and verified; `evaluate` and `verify` agree on its hard-violation count or the solver raises. Locked events are bit-identical to the input.
8. **Profiling report** (`scripts/profile_sa.py`, printed and recorded in `docs/decisions.md`): iterations per second on `data/base` (**target >= 1,000/s; investigate if lower**), time split (proposal / delta / apply / conflict refresh), acceptance-rate trajectory, calibrated `T_0` on base, `scaled_50` and `scaled_150`, and the evaluations that correspond to about 60 s (this sets the default `max_evaluations`, decision B7).
9. **Feasibility target** (PRD §1.5, reported, not a unit-test gate): HV = 0 on `data/base` in at least 9 of 10 seeds (0–9) at the default budget, plus a first comparison datapoint against the GA at equal wall-clock (SA mean soft cost vs the GA's about 11.07 at 60 s). If SA is below 9/10, deliver `move_stats`, the acceptance trajectory and a tuning note instead of hiding it.
10. `pytest` passes the full suite (Specs 1–3 tests plus `tests/test_sa.py`; the `slow` test may be excluded with `-m "not slow"`).
11. Every public function has a docstring explaining **why** the design choice was made (viva readiness).

---

## 13. Suggested Implementation Order

1. Spec additions of §3 (`make_streams(names=...)`, `sample_legal_move(allowed=...)`) with test 12.
2. `sa_schedule.py`: both schedules and `calibrate_t0`, tests 2 and 3 (pure code first; no solver loop needed).
3. `sa_moves.py`: `MoveSelector` and the conflict-set cache, tests 5 and 4's selector part.
4. `sa.py`: `resolve_params` (1), the loop with Metropolis (4), incremental consistency in a debug run (6), result assembly (10), determinism (7), tiny-dataset end-to-end (13).
5. Reheating (9) and stop reasons (8); warm start and locked events (11).
6. `scripts/profile_sa.py`, base integration run (14), set the default `max_evaluations`, run the 10-seed feasibility check; log numbers in `docs/decisions.md`.
7. Update `README.md` and `CONTEXT.md` §8 with the SA interface notes and decisions B1–B7.

---

## 14. Decisions Made in This Spec (reversible; log in `docs/decisions.md`)

| # | Decision | Default | Why / how to change |
| :--- | :--- | :--- | :--- |
| B1 | Cooling default | `"budget"` (exponential to `T_min` within the budget) instead of PRD's geometric `alpha = 0.999` | `alpha = 0.999` needs about 1.7M moves; `"geometric"` stays available for E5 |
| B2 | `T_0` calibration set | worsening moves with `d_hv <= 0` only; target acceptance 0.8 | Hard-violating moves would inflate `T_0` to about `W_H` |
| B3 | Move mix and `q` | 0.4 / 0.25 / 0.15 / 0.1 / 0.1 and `q = 0.5` (PRD) | `move_mix`, `conflict_bias_q` |
| B4 | Moves per temperature | `L = max(20, round(1.0 * num_events))` | `moves_per_temp_factor` (the PRD leaves `c` open) |
| B5 | Reheat / stagnation rules | `M = 40`, `beta = 0.3`, `R = 2`, no reheat after 80% progress; stagnation gated at 50% progress and after reheats are exhausted | PRD gives `beta` only; the gating is a correctness safeguard |
| B6 | Evaluation counting | 1 per `delta_total` (calibration included); no double count on apply | Same unit as the GA; wall-clock per evaluation reported separately |
| B7 | Default budget | `max_evaluations = 60000` | Placeholder; set from the profiling in criterion 8 |

---

## 15. Handoff Notes for Specs 5–7

- **Spec 5 (Repair):** Level 3's restricted search is `sa.solve_from(problem, params, seed, initial_solution=current, movable_events=affected_neighbourhood)` with a small budget and the perturbation term handled outside `evaluate`. Locked events are guaranteed unchanged.
- **Spec 6 (GUI):** parameter panels are generated from `sa.DEFAULT_PARAMS` and the ranges in §4.1; `T_0` auto/manual maps to `t0=None` or a number; the live chart reads `ProgressEvent` (`temperature`, `acceptance_rate`); Stop works through the callback returning `False`; show `verification` before any "Verified" badge.
- **Spec 7 (Experiments):** E5 SA sweeps map to parameters: `alpha` (with `cooling="geometric"`, interpret with the budget in mind), manual `t0`, cooling type (`"budget"` vs `"geometric"`), conflict bias on/off (`conflict_bias_q` 0.5 vs 0), reheating on/off (`max_reheats` 0 vs 2), `move_mix`. E1–E4 use equal wall-clock as the headline and equal evaluations as secondary, with `eval_time_ms` shown alongside. `move_stats`, the acceptance trajectory and `calibration` feed the discussion.

---

## 16. Known Risks

| Risk | Why it matters | Mitigation in this spec |
| :--- | :--- | :--- |
| Feasible region fragmented at low `T` | Lecture rooms are about 94% utilised; once `HV = 0`, many moves re-introduce a clash (`Δ ~ 1000`) and are always rejected, so SA may be trapped in a poor feasible pocket | `move_stats` and acceptance trajectory expose it; reheating; if it bites, run an SA variant with a reduced `hard_weight` on a config copy as a documented experiment (no code change) |
| Cooling mismatched to the budget | A schedule that is still hot, or cold too early, wrecks the comparison | Budget schedule ends at `T_min` exactly; geometric mode reports `final_temperature` |
| Premature stop while hot | Stagnation fires at a high temperature with a mediocre best | Progress gating (decision B5) and test 8 |
| `T_0` poorly calibrated | Too high is a random walk, too low is greedy descent | Bisection to a measured acceptance; fallback flagged in `extra["calibration"]` |
| Per-move overhead dominates | `sample_legal_move` and Python bookkeeping can exceed the 0.5 ms delta | `extra["timing"]` split; criterion 8 target of at least 1,000 iterations/s |
| Unfair "equal evaluations" comparison | One SA evaluation is about 10x cheaper than one GA full evaluation | Equal wall-clock as headline, `eval_time_ms` reported, wording fixed in §8 |
| Stale conflict set | Biased selection silently misdirected | Recompute after every accepted move while `HV > 0`; debug equality check in tests |
