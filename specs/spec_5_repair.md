# Spec 5: Dynamic Re-scheduling (Minimal-Perturbation Repair), Versioning & Diff

- **Module Path:** `timetabler/repair/`
- **Target Timeline:** Week 2, Days 10–12 (can start as soon as Spec 4 is merged)
- **Depends on:** Spec 1 (`Dataset`, validation pre-checks), Spec 2 (`Problem`, `build_problem`, `Solution`, `Move`, `delta_total`, `apply_move_inplace`, `undo_move`, `current_cost`, `evaluate`, `verify`, `explain_domain`, `conflict_events`), Spec 3 (`SolverContext`, `LightOccupancy`, `vector_clash_counts`, `EvalCounter`, `SolveResult`), Spec 4 (`sa.solve_from` with `initial_solution` and `movable_events`)
- **Dependencies:** `numpy>=1.24`, `pytest` (Zero forbidden solver libraries)
- **Consumed by:** Spec 6 (Re-schedule page, diff view, apply/undo, CSV export), Spec 7 (E9 repair evaluation)

---

## 1. Objective & Scope

When an existing timetable is hit by a disruption (a teacher becomes unavailable or a room closes), fix it **with as few visible changes as possible** and prove the result is valid. PRD §5.4 defines the behaviour; this spec turns it into an engine with no GUI code:

1. **Disruption model:** `Disruption`, constructors for teacher/room, a pure `apply_disruption(dataset, disruption)`, and a cheap `preview_disruption` for the GUI's "N events directly hit" message.
2. **Minimal-perturbation objective:** `RepairCost(x') = Cost(x') + λ · Σ_e δ(e)` (λ default 20), implemented as an incremental `RepairPenalty` outside `evaluate`.
3. **Three-level repair:** Level 1 local reinsertion, Level 2 ejection chain, Level 3 bounded restricted SA over an unlocked neighbourhood, plus a fail-safe that returns the best partial result with reasons.
4. **Impossible disruptions** return a clear explanation and **never crash**.
5. **Versions and diff:** immutable snapshots (`vN`, `vN+1`), apply/undo, event-level diff, CSV rows for communicating changes.
6. **Baselines for E9:** `full_resolve` (from scratch or warm start) and a seeded `random_disruption` scenario generator.

**Non-goals:** GUI widgets (Spec 6), the E9 batch runner, plots and statistics (Spec 7), substitute-teacher suggestions and "new CSP event added" disruptions (PRD marks them P2; the data model leaves room for them).

**Principle (PRD §2.3):** repair uses the **same** `Problem`, evaluator, move operators and verifier as GA and SA. It only adds the perturbation term and the locking logic.

---

## 2. File Structure

```text
timetabler/repair/
├── __init__.py          # Exports repair, RepairResult, Disruption, teacher_unavailable, room_closed,
│                        #   preview_disruption, apply_disruption, full_resolve, random_disruption,
│                        #   VersionStore, TimetableVersion, diff_solutions, diff_rows, diff_to_csv
├── disruption.py        # Disruption, constructors, apply_disruption(), preview_disruption(), precheck
├── perturbation.py      # event_delta(), RepairPenalty (PenaltyTerm), related_neighbourhood(), unlock_neighbourhood()
├── levels.py            # level1_reinsert(), level2_eject(), level3_search()
├── repair.py            # repair(), RepairResult, EventChange, UnplaceableEvent, full_resolve()
├── scenarios.py         # random_disruption() for tests and Spec 7 E9
└── versions.py          # TimetableVersion, VersionStore, diff_solutions(), diff_rows(), diff_to_csv()

tests/
├── test_repair.py                 # fast tests (small scenarios) + one @slow 20-scenario test
└── test_no_global_random.py       # (existing) extend scan roots to include timetabler/repair/
scripts/
└── profile_repair.py              # criterion 9 profiling over 20 random scenarios
docs/decisions.md                  # append decisions C1–C9
```

---

## 3. Required Additions to Earlier Specs (small, additive, default-preserving)

1. **Spec 4, `sa.solve_from(..., penalty: PenaltyTerm | None = None)`** and a `PenaltyTerm` protocol in `solvers/common.py`:

```python
class PenaltyTerm(Protocol):
    def value(self) -> float: ...                                              # current penalty total
    def delta(self, problem: Problem, solution: Solution, move: Move) -> float: ...   # change if `move` were applied
    def apply(self, problem: Problem, solution: Solution, move: Move) -> None: ... # called after an accepted move
```

   With `penalty=None` the SA must behave **bit-for-bit as before** (regression test). With a penalty: the Metropolis step, `T_0` calibration, best-tracking and stagnation use `d_total + penalty.delta(...)`; the logged `current_cost`/`best_cost` columns and the `ProgressEvent` include the penalty (`extra["penalty_included"] = True`); `SolveResult.best_cost` stays the true `evaluate(...)` breakdown and `extra["penalty"]` holds the final penalty value.
2. **Spec 2, `move_effects(problem, solution, move) -> list[tuple[int, Placement]]`** exported from `timetabler.constraints`: the `(event_idx, new_placement)` pairs a legal move would produce (one pair for relocate/room/day, two for swap/lab_swap). `RepairPenalty.delta` needs it so the move semantics are never re-implemented.
3. **Spec 2, `EmptyDomainError`** must expose `.events: list[str]` and `.explanations: list[DomainExplanation]` (add the attributes if missing).
4. **Spec 1, `validate_dataset(dataset: Dataset) -> ValidationReport`:** Pass 3 (feasibility pre-checks) runnable on an in-memory `Dataset`. If it exists only inside `load_dataset`, extract it **without changing behaviour** (existing loader tests must still pass).

---

## 4. Disruption Model (`timetabler/repair/disruption.py`)

```python
@dataclass(frozen=True)
class Disruption:
    kind: Literal["teacher_unavailable", "room_closed"]
    entity_id: str                       # teacher_id or room_id
    slots: tuple[int, ...]               # sorted, unique flat slot indices (0 .. total_slots-1)
    label: str                           # human-readable, e.g. "Faculty 07 unavailable Tue"

def teacher_unavailable(dataset: Dataset, teacher_id: str, *, days: Sequence[str] | None = None,
                        periods: Sequence[int] | None = None, whole_week: bool = False) -> Disruption
def room_closed(dataset: Dataset, room_id: str, *, days=None, periods=None, whole_week=False) -> Disruption
```

- Slot resolution: `whole_week` -> every slot; `days` only -> every period of those days; `days` + `periods` -> that product; `periods` without `days` -> that period on every day. Unknown entity, unknown day or out-of-range period raises `ValueError` with a message the GUI can show.
- A disruption whose slots touch no event is **valid** (the repair returns `status="no_op"`).

```python
def apply_disruption(dataset: Dataset, disruption: Disruption) -> Dataset
```

**Pure** (the input dataset is never mutated; use `model_copy`): teacher -> every `(teacher_id, slot)` availability entry in `disruption.slots` becomes `"blocked"`; room -> `closed_slots` becomes the sorted union with `disruption.slots`. Applying the same disruption twice gives an equal dataset.

```python
@dataclass(frozen=True)
class DisruptionPreview:
    affected_events: tuple[str, ...]     # event ids whose CURRENT placement is hit
    count: int
    by_section: dict[str, int]
    by_teacher: dict[str, int]

def preview_disruption(problem: Problem, solution: Solution, disruption: Disruption) -> DisruptionPreview
```

Cheap (no problem rebuild): a teacher disruption hits events of that teacher occupying a disrupted slot; a room disruption hits events whose `room_idx` is that room and that occupy a disrupted slot. The preview **must equal** the affected set `A` computed after the rebuild (tested).

### 4.1 Feasibility pre-check

```python
def precheck(old_dataset: Dataset, new_dataset: Dataset) -> list[ValidationIssue]
```

Runs Spec 1's `validate_dataset` on both and returns the **new** ERROR issues (code + entity not present before). Typical hits: `E_TEACHER_OVERLOAD` (the disruption leaves a teacher with fewer available slots than demanded), `E_SECTION_OVERLOAD`, `E_NO_SUITABLE_ROOM`, `E_NO_LAB_BLOCK`, `E_GLOBAL_CAPACITY`. Any new ERROR means **no timetable can exist**, so repair returns `status="impossible"` immediately, without running a solver.

---

## 5. Perturbation Objective (`timetabler/repair/perturbation.py`)

### 5.1 Per-event penalty

```text
δ(e) = 0                                   if the placement equals the baseline placement
     = 1                                   if only the room changed (same start slot)
     = 2                                   if the slot changed on the same day
     = 3                                   if the day changed
       + (number of sections of e − 1)     added when δ > 0 (a shared elective affects every attached section)
```

Lab blocks are one event (duration 3 changes once). `day = start_slot // slots_per_day`. The baseline is the **original** placement before the disruption.

```python
def event_delta(problem: Problem, event_idx: int, baseline: Placement, new: Placement) -> int
```

### 5.2 `RepairPenalty` (implements `PenaltyTerm`)

```python
class RepairPenalty:
    def __init__(self, problem: Problem, baseline_placements: Sequence[Placement], lam: float,
                 current_placements: Sequence[Placement]): ...
    # value() == lam * sum_e event_delta(...) for the placements it is tracking
    # delta(problem, solution, move): uses move_effects(...); only the touched events are recomputed
    # apply(problem, solution, move): updates the tracked placements and the running sum
    def perturbation(self) -> int      # raw sum_e delta(e), before lam
```

Test: after any sequence of random legal moves, the incrementally tracked value equals a from-scratch recomputation from the placements.

### 5.3 Neighbourhoods

```python
def related_neighbourhood(problem, baseline_solution, affected: Sequence[int], days: int = 1) -> list[int]
def unlock_neighbourhood(problem, baseline_solution, affected: Sequence[int], days: int = 1, cap: int = 80) -> list[int]
```

Let `A` be the affected events, `T_A` their teachers, `S_A` their sections, `Ty_A` their room types, `D_A` the days of their **baseline** placements.

- **`related_neighbourhood`** (used for the report metric `neighbourhood_size`): events not in `A` that share a teacher **or** a section with `A` and have a baseline slot within `days` of some day in `D_A`. `neighbourhood_size = |A| + |related|`.
- **`unlock_neighbourhood`** (the Level 3 search space, PRD step 8): events not in `A` that share a teacher, a section **or a room type** with `A` and lie within `days` of `D_A`. Ranked by (shares teacher or section first, then day distance, then event id) and truncated to `cap`. The movable set for Level 3 is `A ∪ unlock_neighbourhood`.

---

## 6. Repair Engine (`timetabler/repair/repair.py`, `levels.py`)

### 6.1 Public API

```python
def repair(problem: Problem, solution: Solution, disruption: Disruption,
           params: dict[str, Any] | None = None, seed: int = 0) -> RepairResult

def resolve_repair_params(params: dict[str, Any] | None) -> dict[str, Any]   # defaults, validation, unknown keys raise
```

Deviation from PRD §2.3 (`repair(solution, disruption, params)`): the `problem` and a `seed` are required, because the solution alone cannot name its events, domains or weights, and Level 3 is seeded (decision C1).

### 6.2 Parameters

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `lambda_perturbation` | `20.0` | λ in `RepairCost` (PRD) |
| `max_level` | `3` | highest level allowed (`1`, `2` or `3`; used by E9 ablations) |
| `level1_passes` | `2` | sweeps over the affected events |
| `ejection_depth` | `2` | PRD `k` |
| `ejection_candidates` | `10` | top candidate placements examined per event at Level 2 |
| `max_blockers` | `2` | a candidate with more blocking events is skipped |
| `level2_time_cap_s` | `2.0` | wall-clock safety cap for Level 2 |
| `neighbourhood_days` | `1` | ± days for both neighbourhoods |
| `neighbourhood_cap` | `80` | maximum unlocked neighbours at Level 3 |
| `level3_max_evaluations` | `2500` | SA evaluation cap at Level 3 (deterministic) |
| `level3_time_cap_s` | `2.0` | PRD "2 s budget" as a safety cap (flags `deterministic=False` only if it fires) |
| `level3_sa_params` | `{"t0_accept": 0.5, "conflict_bias_q": 0.7, "max_reheats": 0, "stagnation_steps": None}` | merged over SA defaults |
| `time_cap_s` | `10.0` | overall cap; the best state so far is returned when it fires |

Unknown or out-of-range values raise `ValueError`.

### 6.3 Flow

```text
0. Resolve params. Validate the disruption entity (ValueError if unknown).
1. new_dataset = apply_disruption(problem.dataset, disruption)
2. issues = precheck(problem.dataset, new_dataset); if any: return status "impossible" (explanations from the issues)
3. try new_problem = build_problem(new_dataset, hard_rules=problem.hard_rules)
   except EmptyDomainError as e: return status "impossible" (explanations from e.explanations); baseline untouched
   (events, ids and order are identical to the old problem; only some domains shrank)
4. A = events whose baseline placement is NOT in new_problem.domain_sets (the "directly hit" set);
   if A is empty: return status "no_op" (solution = baseline placements on new_problem, level 0)
5. Provisional placement: copy the baseline; for each e in A (sorted by domain size, then id) pick the in-domain placement
   minimising hard_weight * clash + dom_static against the non-A events (SolverContext + LightOccupancy). This gives a
   domain-legal Solution (so the cache is valid) while perturbation is still measured against the ORIGINAL placements.
6. Level 1 (local reinsertion). If HV == 0 -> finish.
7. Level 2 (ejection chain), if max_level >= 2. If HV == 0 -> finish.
8. Level 3 (restricted SA), if max_level >= 3.
9. Keep the best state by (hv, repair_cost) seen after each level; never return something worse than an earlier level.
10. finalize: diff vs baseline, verify, cost_after, status "repaired" (HV == 0) or "partial".
```

### 6.4 Level 1: local reinsertion (PRD step 6)

For each `e` in `A` in a deterministic order (domain size ascending, then event id), with **every other event locked**:
1. Enumerate **all** placements in `e`'s new domain. For each candidate compute `key = delta_total(relocate).d_total + penalty.delta(...)`; `d_total` already contains `hard_weight * ΔHV`.
2. Choose the minimum key; ties break by `(δ, start, room)`. Apply it in place, update the penalty, lock `e`.
3. Repeat for up to `level1_passes` sweeps while `HV > 0`.

The PRD's "cheap alternative first" (same slot in another room, same day in another slot) needs no special pass: those candidates have the lowest `δ`, so with `λ = 20` the key prefers them whenever the soft cost is comparable. Cost: about `|A| * |domain| * 0.5 ms` (well under 1 s for typical `A`).

### 6.5 Level 2: ejection chain (PRD step 7)

Runs only for events still involved in a hard violation after Level 1 (ordered: events in `A` first, then the others, by id).

```text
eject(e, depth, tabu):
    candidates = top `ejection_candidates` placements of e by (clash count, then lambda*delta + dom_static)
    for cand in candidates:
        blockers = events that would clash with e at cand (teacher, room or section), excluding tabu
        if no blockers: place e at cand; success
        if depth == 0 or len(blockers) > max_blockers: continue
        place e at cand tentatively (keep the undo token)
        for each blocker b: move b to a placement with zero clashes (minimising lambda*delta + dom_static);
                            if none exists and depth > 1: eject(b, depth-1, tabu ∪ {e})
        if every blocker was relocated: commit; success
        else: roll back every tentative move with `undo_move` (state bit-identical to before)
    return failure
```

Rules: depth ≤ `ejection_depth`; only the events actually ejected may move; every attempt is **fully rolled back** on failure (tested by comparing placements before and after a failed attempt); the pass stops at `level2_time_cap_s`. An ejected event is recorded with `reason="ejected_blocker"` and its δ counts in the perturbation.

### 6.6 Level 3: bounded restricted SA (PRD step 8)

```python
sa.solve_from(new_problem, sa_params, seed, initial_solution=working,
              movable_events=A ∪ unlock_neighbourhood(...), penalty=RepairPenalty(...))
```

with `sa_params = merge(SA defaults, level3_sa_params, {"max_evaluations": level3_max_evaluations, "time_budget_s": level3_time_cap_s})`. Calibration is **included** in the evaluation cap. Events outside the unlocked set are byte-for-byte unchanged (guaranteed by `movable_events`). The SA's best-state tracking uses cost + penalty, so Level 3 can never return a worse repair cost than it started with. Events that move at Level 3 and were not in `A` get `reason="neighbourhood_reopt"`, and the result carries a warning `"Level 3 used: k events outside the directly affected set moved"`.

### 6.7 Fail-safe (PRD step 9)

If `HV > 0` after the last permitted level: `status="partial"`, return the best state, and list **unplaceable events** (events still involved in a hard violation plus any event whose domain is empty) with `explain_domain` output, so the user sees *which filter* removed the candidates. The result also carries `suggested_action="full_resolve"`. `full_resolve(...)` (below) is the one-call warm-start fallback.

### 6.8 Result types

```python
@dataclass(frozen=True)
class EventChange:
    event_id: str
    old: Placement; new: Placement
    old_day: str; old_period: int; new_day: str; new_period: int
    old_room_id: str; new_room_id: str
    kind: Literal["room", "slot_same_day", "day"]
    delta: int                                   # δ(e) including the extra-section term
    level: Literal[1, 2, 3]                      # level at which the final placement was set
    reason: Literal["directly_hit", "ejected_blocker", "neighbourhood_reopt"]

@dataclass(frozen=True)
class UnplaceableEvent:
    event_id: str
    reason: str                                  # one-sentence human explanation
    explanation: DomainExplanation | None        # per-filter removal counts (None if the domain is non-empty)

@dataclass
class RepairResult:
    status: Literal["repaired", "partial", "impossible", "no_op"]
    disruption: Disruption
    baseline_solution: Solution                  # original, on the OLD problem (never mutated)
    new_problem: Problem | None                  # None only for "impossible"
    solution: Solution | None                    # repaired / best partial (None for "impossible")
    affected_events: tuple[str, ...]             # A
    changes: list[EventChange]                   # EXACT diff vs baseline (sorted by event id)
    moved_count: int                             # len(changes)
    neighbourhood_size: int                      # |A| + |related_neighbourhood|
    moved_fraction: float                        # moved_count / neighbourhood_size (0 when no events)
    perturbation: float                          # sum of δ(e) (raw)
    cost_before: CostBreakdown                   # old problem
    cost_after: CostBreakdown | None             # new problem
    soft_before: float; soft_after: float | None; delta_soft: float | None   # total - hard_penalty
    repair_cost: float | None                    # cost_after.total + lambda * perturbation
    level_reached: Literal[0, 1, 2, 3]
    unplaceable: list[UnplaceableEvent]
    issues: list[ValidationIssue]                # pre-check ERRORs for "impossible"
    verification: VerificationReport | None
    feasible: bool                               # == verification.is_feasible (False for impossible)
    runtime_s: float
    params: dict[str, Any]                       # resolved, JSON-serialisable
    seed: int
    evaluations: int; full_evaluations: int; delta_evaluations: int
    deterministic: bool                          # False iff a wall-clock cap decided anything
    warnings: list[str]
    suggested_action: str | None                 # "full_resolve" for partial results
    stats: dict[str, Any]                        # per-level seconds, candidates tried, ejection attempts/successes, ...

    def to_dict(self) -> dict[str, Any]          # JSON-safe summary without placements
```

**Soft-cost comparison caveat (decision C8):** the new problem's static normalisers can differ from the old one (for example S6 uses active days, which a blocked day reduces), so `delta_soft` compares costs under slightly different denominators; it is the honest "what the planner sees" figure. E9's repair-vs-resolve comparison uses costs from the **same** new problem and is exactly apples-to-apples.

---

## 7. Baselines & Scenarios

```python
def full_resolve(problem: Problem, baseline_solution: Solution, disruption: Disruption,
                 algorithm: Literal["sa", "ga"] = "sa", params: dict | None = None, seed: int = 0,
                 warm_start: bool = True) -> RepairResult
```

Builds the new problem exactly as `repair` does (same pre-check, same impossible handling), then runs the chosen solver on the **whole** problem: warm start = the provisional placement from step 5 (`sa.solve_from(initial_solution=...)` or `ga.solve_from(initial_population=[...])`), cold = `solve(...)` from scratch. Returns a `RepairResult` with `changes`, `moved_count`, `perturbation`, `delta_soft` and runtime **computed with the same code** so E9 compares like with like. `level_reached = 0`, `stats["strategy"] = "full_resolve_warm" | "full_resolve_cold"`.

```python
def random_disruption(problem: Problem, solution: Solution, rng: np.random.Generator,
                      kind: Literal["teacher_unavailable", "room_closed"] | None = None,
                      scope: Literal["day", "week", "slots"] | None = None) -> Disruption
```

Deterministic given `rng`; picks a teacher/room that has at least one event in `solution`, a random day (and for `"slots"` a random block of 2–3 consecutive periods); redraws until the preview hits at least one event (never a no-op). `kind=None`/`scope=None` choose randomly (scope weights: day 0.6, slots 0.3, week 0.1).

---

## 8. Versions & Diff (`timetabler/repair/versions.py`)

GUI-free logic that Spec 6 only displays (PRD steps 2, 10, 11).

```python
@dataclass(frozen=True)
class TimetableVersion:
    version: int                       # 0, 1, 2, ...
    label: str                         # e.g. "v0 baseline", "v1 after: Faculty 07 unavailable Tue"
    problem: Problem
    solution: Solution                 # a private clone: later mutation of the caller's object never changes it
    parent: int | None
    disruption: Disruption | None
    repair_summary: dict | None        # RepairResult.to_dict() or None

class VersionStore:
    def __init__(self, problem: Problem, solution: Solution, label: str = "v0 baseline"): ...
    @property
    def current(self) -> TimetableVersion
    def history(self) -> list[TimetableVersion]
    def apply(self, result: RepairResult) -> TimetableVersion     # creates vN+1; only status "repaired"/"no_op"; else ValueError
    def undo(self) -> TimetableVersion | None                     # back to the parent; None at v0; vN+1 stays in history
    def redo(self) -> TimetableVersion | None
```

```python
def diff_solutions(old_problem: Problem, old: Solution, new_problem: Problem, new: Solution) -> list[EventChange]
def diff_rows(changes: Sequence[EventChange]) -> list[dict[str, str | int]]
def diff_to_csv(changes: Sequence[EventChange]) -> str
```

`diff_rows` columns (fixed order, used by the CSV export): `event_id, course_id, sections, teacher_id, old_day, old_period, old_room, new_day, new_period, new_room, change_kind, delta, level, reason`. `diff_solutions` is an **independent** from-scratch diff used both by `repair` (to build `changes`) and by tests as the oracle.

---

## 9. Design Rationale (for the report and the viva)

| Decision | Why |
| :--- | :--- |
| Freeze everything outside the affected set, then widen only if needed | The user's real goal is minimal visible change; the first level that reaches HV = 0 wins, so most disruptions touch only the directly hit events |
| `λ = 20` and the δ scale (room 1, slot 2, day 3) | A feasible local fix must beat a global re-optimisation; day changes hurt students most (PRD assumption, still to be confirmed with Mr. Haroon) |
| Perturbation term kept **outside** `evaluate` | The evaluator stays identical for GA, SA and repair; the penalty is relative to a baseline that only exists during repair |
| Exhaustive Level 1 over the whole new domain | A domain has about 100–200 placements and a delta costs about 0.5 ms; exhaustive search is cheap and avoids heuristics for the common case |
| Ejection chain with full rollback | Lets one blocker move instead of re-optimising a neighbourhood, with a provable "no side effects on failure" property |
| Level 3 reuses SA with a penalty hook | One move implementation and one acceptance rule for the whole project; the hook is a small additive change, not a second optimiser |
| Pre-check before searching | A disruption that makes the data infeasible (teacher overload) gets an instant, precise explanation instead of a failed 10-second search |
| Versions are immutable clones | Undo and the diff are always exact; no aliasing bugs when the GUI mutates a working copy |

---

## 10. Tests (`tests/test_repair.py`)

Use Spec 2's `tiny_dataset` for crafted scenarios and the session-scoped base problem and a solved base solution (from `sa.solve` with a small budget, or the Spec 2 witness) for realistic ones. The 20-scenario test is `@pytest.mark.slow`; a 3-scenario version runs in the fast suite.

1. **Disruption construction:** teacher/room with `days`, `periods`, `whole_week` give exactly the expected flat slots; unknown entity, day or period raises `ValueError`; a disruption touching no event is accepted.
2. **`apply_disruption` is pure and exact:** the input dataset (and the original `Problem`) are unchanged; teacher availability becomes `blocked` for exactly the given slots; room `closed_slots` is the sorted union; applying twice is idempotent.
3. **Preview equals `A`:** for 30 random disruptions (both kinds), `preview_disruption(...).affected_events` equals the affected set from the rebuilt problem **and** equals the events that the independent `verify` flags for blocked-slot / room-closure violations of the baseline under the new problem.
4. **Rebuilt problem:** events (ids, order) identical; domains of events unrelated to the disrupted entity are unchanged except for removed closed-room placements; no removed placement remains; no new placement appears.
5. **δ table:** hand-checked cases: unchanged 0; room only 1; slot change same day 2; day change 3; a two-section shared elective moved by slot gives 2 + 1; a 3-slot lab moved gives one event's δ.
6. **`RepairPenalty` incremental:** after 2,000 random legal moves (all five kinds), `value()` equals a from-scratch recomputation; `delta()` equals `value_after - value_before` for each move; `move_effects` agrees with `apply_move` placements.
7. **Neighbourhoods:** hand-built case checks the exact related and unlock sets (shared teacher, shared section, room type, day window, cap and ranking); `unlock_neighbourhood` never contains an event of `A`.
8. **Level 1:** crafted scenario with a free alternative: only `A` changes, HV = 0, `level_reached == 1`, `status == "repaired"`; with equal soft cost the room-only change (δ = 1) is chosen over a day change (δ = 3); results are deterministic.
9. **Level 2:** crafted scenario where the only free placement needs one blocker to move: repaired at level 2, the blocker appears with `reason="ejected_blocker"`; a crafted impossible ejection (blockers cannot move) leaves the **placements bit-identical** to before the attempt (rollback property, also checked over random attempts); depth and `max_blockers` limits respected.
10. **Level 3:** crafted scenario needing unlocked neighbours: repaired at level 3, moved neighbours labelled `neighbourhood_reopt`, the warning present; every event outside `A ∪ unlock_neighbourhood` is byte-for-byte unchanged.
11. **Byte-for-byte guarantee:** over random base scenarios, every event not listed in `changes` has an identical placement; `changes` equals the independent `diff_solutions` oracle; every changed event is in `A`, an ejected blocker or in the Level 3 movable set.
12. **Never worse than an earlier level:** the returned state's `(hv, repair_cost)` is lexicographically ≤ the state after each earlier level (instrumented via `stats`).
13. **Impossible and partial:** (a) the only capacity-55 room family closed for the week so shared electives have an empty domain -> `status="impossible"`, `issues`/`unplaceable` name the events with filter counts, no exception, no solver evaluations, baseline untouched; (b) a whole-week teacher removal -> pre-check `E_TEACHER_OVERLOAD`, status `impossible`; (c) a crafted case with non-empty domains but no feasible fix -> `status="partial"`, HV reported, `unplaceable` non-empty, `suggested_action="full_resolve"`, the best partial state returned.
14. **Correctness of results:** every `repaired` result passes `verify` on `new_problem` with 0 violations; `cost_after` equals a fresh `evaluate`; `repair_cost == cost_after.total + lambda * perturbation` within 1e-9; `soft_after - soft_before == delta_soft`.
15. **Determinism:** the same `(problem, solution, disruption, params, seed)` gives identical changes and stats (Level 3 included, with the evaluation cap deterministic); `deterministic` is `False` only when a time cap fires.
16. **SA penalty hook (Spec 4 addition):** `solve_from(penalty=None)` is **bit-for-bit** identical to the pre-change behaviour (placements, history except `elapsed_s`, counts) on `tiny_dataset`; with a large λ and a movable subset the final perturbation is not larger than without the penalty on the same seed (5 seeds, mean); calibration and best tracking include the penalty.
17. **Versions and diff:** `VersionStore` stores clones (mutating the caller's solution later changes nothing); `apply` creates `vN+1` with the parent link and only accepts `repaired`/`no_op`; `undo` restores the **bit-identical** `vN` solution and problem; `undo` at `v0` returns `None`; `redo` works; `diff_rows` has the fixed columns; `diff_to_csv` round-trips through `csv`.
18. **`full_resolve`:** cold and warm both reach HV = 0 on a small scenario with a small budget and report `moved_count`, `perturbation`, `delta_soft` via the same code as `repair`; the warm start's initial cost equals the provisional state's cost.
19. **`random_disruption`:** deterministic per `rng` seed; never a no-op; covers both kinds and all scopes over 200 draws.
20. **Scenario test (`@slow`):** 20 random base scenarios (teacher day, room day, a few `slots`): report success rate, median moved events, `moved_fraction`, `delta_soft`, runtime and level distribution; **assert** every result passes `verify` when `repaired`, the median runtime < 10 s, no crash, and for each `repaired` result the byte-for-byte property. (HV = 0 success rate is reported, not gated; see risks.)
21. **Static checks:** `timetabler/repair/` is covered by `test_no_forbidden_imports.py` and `test_no_global_random.py`; it imports `model`/`constraints`/`solvers`/`data` only through their package `__init__` exports.

---

## 11. Acceptance Criteria

1. `repair(problem, solution, disruption, params, seed)` returns the `RepairResult` of §6.8 for teacher-unavailable and room-closed disruptions (day, slot-block and whole-week scopes); unknown entities raise `ValueError`.
2. **PRD acceptance:** removing one teacher for a full day, or closing one lecture room for a day, on the base dataset gives HV = 0 with changes limited to `A` plus a small neighbourhood. Reported over 20 random scenarios: median events moved, `moved_fraction` (target about 10% or less of the neighbourhood), `delta_soft`, runtime (target < 10 s), success rate, level distribution.
3. **Byte-for-byte unchanged:** events outside `A`, the ejected blockers and the Level 3 movable set never change (regression test 11).
4. **Impossible disruptions** return `status="impossible"` with a precise explanation and never crash; partial results return the best state, the unplaceable events with reasons, and `suggested_action="full_resolve"`.
5. The perturbation term is exact and incremental (test 6); `RepairCost` is reproducible from the reported fields (test 14).
6. Every `repaired` result is independently verified on the new problem.
7. `solve_from(penalty=None)` is bit-for-bit unchanged (Spec 4 regression); all earlier tests still pass.
8. `VersionStore` apply/undo/redo restore bit-identical states; the diff export is deterministic with the fixed columns.
9. **Profiling report** (`scripts/profile_repair.py`, printed and recorded in `docs/decisions.md`): 20 random scenarios of repair; for 5 of them also `full_resolve` (warm and cold, at a reduced evaluation budget, stated). Table: success rate, median/mean moved events, `moved_fraction`, `delta_soft`, runtime, level distribution, repair vs full re-solve on moves, soft cost and runtime. Room-closure and teacher-removal results are reported **separately**.
10. `pytest` passes the full suite (Specs 1–4 tests plus `tests/test_repair.py`; the slow scenario test may be excluded with `-m "not slow"`).
11. Every public function has a docstring explaining **why** the design choice was made (viva readiness).

---

## 12. Suggested Implementation Order

1. Spec additions of §3 (`move_effects`, `EmptyDomainError` attributes, `validate_dataset`, `PenaltyTerm` + `solve_from(penalty=...)` with its bit-for-bit regression test 16).
2. `disruption.py`: constructors, `apply_disruption`, `preview_disruption`, `precheck`; tests 1–4.
3. `perturbation.py`: `event_delta`, `RepairPenalty`, neighbourhoods; tests 5–7.
4. `versions.py` and the independent `diff_solutions`; test 17 (it is the oracle for later tests).
5. `levels.py` Level 1 + `repair.py` skeleton (steps 0–6, finalisation, result types); tests 8, 14.
6. Level 2 with rollback; test 9.
7. Level 3 and the fail-safe; tests 10–13.
8. `scenarios.py`, `full_resolve`; tests 18–19.
9. Determinism, byte-for-byte and slow scenario tests (11, 12, 15, 20); `scripts/profile_repair.py`; record numbers.
10. Update `README.md` and `CONTEXT.md` §8 with the repair interface notes and decisions C1–C9.

---

## 13. Decisions Made in This Spec (reversible; log in `docs/decisions.md`)

| # | Decision | Default | Why / how to change |
| :--- | :--- | :--- | :--- |
| C1 | `repair` signature | `repair(problem, solution, disruption, params, seed)` | PRD omits `problem` and `seed`; both are required to be correct and reproducible |
| C2 | Perturbation baseline | the **original** placements; illegal events get a provisional legal placement only to keep the cache valid | Keeps δ meaningful for the directly hit events |
| C3 | Level 1 | exhaustive over the new domain with exact λ-weighted deltas | Subsumes the PRD's "cheap alternative first" |
| C4 | Level 2 | depth 2, 10 candidates, at most 2 blockers, full rollback | `ejection_depth`, `ejection_candidates`, `max_blockers` |
| C5 | Level 3 | PRD neighbourhood (teacher/section/room type, ±1 day) capped at 80; SA with 2,500 evaluations (or 2 s) and the penalty hook | `neighbourhood_cap`, `level3_*`; the cap keeps the SA move space small |
| C6 | Report metric neighbourhood | `|A|` plus events sharing a teacher or section within ±1 day | Using room type here would make the "about 10%" metric meaningless |
| C7 | Impossible detection | Spec 1 pre-check on the new dataset, then `EmptyDomainError` | Instant explanations; no solver run |
| C8 | Soft-cost delta | computed across old and new problem with their own normalisers | Documented caveat; E9 uses same-problem costs |
| C9 | Versions and diff live in `repair/versions.py` | GUI-free | Spec 6 only displays them |

---

## 14. Handoff Notes for Specs 6–7

- **Spec 6 (GUI):** the dialog builds a `Disruption` with `teacher_unavailable` / `room_closed` (catching `ValueError` for messages); the "N events directly hit" preview is `preview_disruption`; the run button calls `repair(...)` and shows `status`, `level_reached`, `warnings`, `unplaceable` (with the filter explanations) and the before/after grid from `changes`; Apply/Undo use `VersionStore`; the diff export is `diff_to_csv`; a partial result shows a "Run full re-solve from current timetable" button calling `full_resolve(..., warm_start=True)`. Show `verification` before any "Verified" badge.
- **Spec 7 (E9):** scenarios come from `random_disruption` with seeded generators (20 per run; report teacher and room cases separately); compare `repair` against `full_resolve` (cold and warm) on `moved_count`, `perturbation`, `delta_soft`, runtime and success rate using the shared fields; `stats` gives the level breakdown; `max_level` in `{1, 2, 3}` supports an ablation of the three levels.

---

## 15. Known Risks

| Risk | Why it matters | Mitigation in this spec |
| :--- | :--- | :--- |
| Lecture rooms are about 94% utilised | Closing a lecture room (especially a capacity-55 one) may have no cheap fix, so Level 3 or the partial path will be common and `moved_fraction` may exceed 10% | Report teacher and room scenarios separately; success rate is reported honestly, not gated; the profile quantifies it |
| Impossible versus hard | A disruption can be solvable only by a large reshuffle that Level 3's cap cannot reach | `partial` status, unplaceable explanations and the `full_resolve` fallback |
| λ dominates soft cost | With `λ = 20` against soft deltas of about 0.1–1, Level 3 SA may barely improve soft cost | Intended (minimal change first); `lambda_perturbation` is a parameter, and the E9 table shows the trade-off |
| Soft-cost comparison across problems | Normalisers change when availability changes, so `delta_soft` is not exact | Caveat in §6.8; E9 compares on the same new problem |
| Baseline events with illegal placements breaking the cache | Spec 2 caches assume domain-legal placements | The provisional placement step guarantees a legal working solution |
| Rollback bugs in Level 2 | A failed ejection that leaves residue silently corrupts the timetable | Placement bit-identity test after failed attempts, plus the final independent `verify` |
| SA penalty hook changing Spec 4 behaviour | Regressions in the shared solver | `penalty=None` bit-for-bit regression test (test 16) |
| Day-change-is-worse assumption unconfirmed | δ scale (1/2/3) is a PRD assumption | Confirm with Mr. Haroon; the scale lives in one function |
