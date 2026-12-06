# Spec 2: Event Expansion, Domain Filtering, Constraint Engine, Delta Evaluator & Independent Verifier

- **Module Paths:** `timetabler/model/`, `timetabler/constraints/`
- **Target Timeline:** Week 1, Days 3–7 (interfaces frozen on Day 2; exit gate = `verify()` tested and delta matches full evaluation)
- **Depends on:** Spec 1 (`timetabler.data.Dataset`, `load_dataset`, `generate_base_dataset`, `scale_dataset`)
- **Dependencies:** `numpy>=1.24`, `pydantic>=2.0`, `pytest` (Zero forbidden solver libraries)
- **Consumed by:** Spec 3 (GA), Spec 4 (SA), Spec 5 (Repair), Spec 6 (GUI), Spec 7 (Experiments)

---

## 1. Objective & Scope

Turn a validated `Dataset` into a deterministic `Problem`, and provide the **single shared evaluation core** every later module uses:

1. **Event expansion:** `Dataset` -> ordered tuple of schedulable `Event`s.
2. **Domain precomputation:** per event, the list of legal `(start_slot, room_idx)` pairs, so H3/H5/H6/H7/H8/H9 hold *by construction*.
3. **Solution representation:** one `Solution` type (array of placements) plus occupancy tables and a `Move` neighbourhood (relocate, swap, room-only, day move, lab-block swap).
4. **Constraint engine:** counted hard constraints (H1, H2, H4, pluggable H10), soft terms S1–S11, `CostBreakdown`, `evaluate()`.
5. **Delta evaluator:** O(small) incremental cost for a candidate `Move`, always checked against full recomputation.
6. **Independent verifier:** `verify()` re-checks everything from scratch, sharing **no code** with the incremental engine.
7. **Solver-support helpers:** `random_solution`, `conflict_events`, `clash_count_for`, `problem_stats`, `explain_domain`.

**Non-goals (belong to later specs):** the constructive heuristic and GA/SA operators (Specs 3/4), repair tiers (Spec 5), any Streamlit code (Spec 6). Spec 2 only provides the primitives they call.

**Why this spec is the riskiest:** if `evaluate`, `delta` and `verify` disagree, GA, SA and the experiments all produce numbers nobody can trust. The acceptance criteria are therefore built around agreement tests, not just "functions exist".

---

## 2. File Structure

```text
timetabler/model/
├── __init__.py          # Exports Event, Problem, build_problem, Solution, Move, random_solution, verify, ...
├── events.py            # Event dataclass + deterministic expansion from offerings
├── problem.py           # Problem dataclass, build_problem(), index maps, problem_stats()
├── domain.py            # Domain precomputation + explain_domain() diagnostics
├── solution.py          # Solution, Move, EvalCache (occupancy tables), apply/undo, random_solution()
└── verify.py            # Independent full verification (no shared code with constraints/)

timetabler/constraints/
├── __init__.py          # Exports evaluate, delta, delta_total, apply_move, CostBreakdown, HardRule, PROFILES
├── hard.py              # H1/H2/H4 counters on occupancy tables + HardRule hook (H10)
├── soft.py              # S1–S11 per-entity raw penalties + static normalisers
├── evaluator.py         # CostBreakdown, evaluate(), weights, normalisation, weight profiles
├── delta.py             # Incremental move evaluation (affected-entity recompute)
└── moves.py             # Move legality checks + neighbour sampling helpers (conflict_events, clash_count_for)

tests/
├── conftest.py          # Tiny hand-built Dataset fixtures + base/scaled fixtures (cached per session)
├── test_constraints.py  # Hand-built violations, soft-term micro-cases, delta-vs-full, verify-vs-evaluate
└── test_no_global_random.py  # Static AST check: no unseeded global random.* / np.random.* calls
```

---

## 3. Design Decisions (Resolves the "Open Decisions" in `CONTEXT.md` §8.2)

Each default below is reversible through config or one constant. Anything the advisor (Mr. Haroon) later overrides should be logged in `docs/decisions.md`.

| # | Question | Decision for Spec 2 | How to change later |
| :--- | :--- | :--- | :--- |
| D1 | `reserved_blocks`: soft or hard? | **Soft (S9)**. Not filtered from domains. | Add an explicit hard flag to `TimetableConfig`, then add filter #6b in `domain.py` |
| D2 | Friday break: hard or soft? | **Follow `config.friday_break_is_hard`** (default `False` -> soft S8, weight 20). | Flip the config flag; domains are rebuilt by `build_problem` |
| D3 | S3 formulation (avoid vs preferred) | Non-negative per-cell cost: `avoid = 1.0`; `preferred = 0.0`; `available = 0.25` **only for teachers who declared at least one `preferred` slot**, else `0.0`. Normaliser = total event-slot cells. | Constants `S3_AVOID_COST`, `S3_AVAILABLE_COST` in `soft.py` |
| D4 | S6 mean definition | Per teacher `t`, let `A_t` = number of days on which `t` has ≥1 non-blocked slot (data-determined, not solution-dependent). `mean_t = total_slots(t) / A_t`; sum `|slots(t,d) - mean_t|` over those `A_t` days only. | Change `teacher_active_days` in `problem.py` |
| D5 | S10 semantics | **Per-week, counted per day.** `no_first_slot`: number of days the section has a class occupying period 0. `no_last_slot`: same for the last period. `free_day` with `target_day`: 1 if the section has any class that day; with `target_day=None`: 1 if the section has classes on **every** day. | Constants in `soft.py` |
| D6 | `Placement.room_idx` type | **Index into `problem.room_ids`** (int) for speed. IDs are only used at the I/O boundary. | n/a |
| D7 | `session_index` base | **1-based**; event id `f"{offering_id}-S{session_index}"` (e.g. `OFF-007-S2`). | n/a |
| D8 | HV counting rule | `HV = sum over resources r in {teacher, section, room, H10} and slots s of C(count(r,s), 2)`. Equivalent to counting overlapping (event, event, slot) incidents **per shared resource**. | n/a (shared by `evaluate` and `verify`) |
| D9 | `teacher.max_daily_slots` | **Not a hard constraint in v1** (no H-id in the assignment). Shipped as an *optional* example H10 rule (`MaxDailySlotsRule`), disabled by default so `HV` matches the PRD. | Pass `hard_rules=(MaxDailySlotsRule(),)` to `build_problem` |

> **Note on `Spec 1` data:** `build_problem` must assert `sum(course.session_lengths) == course.weekly_contact_slots` for every offered course and raise `ProblemBuildError` naming the course otherwise. Spec 1's validator should already guarantee it; this is the safety net that keeps H8 true by construction.

---

## 4. Frozen Interfaces

Names and signatures below are frozen for Specs 3–7. **Additive** fields (with defaults) are allowed; renames and removals are not.

```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

# ---------- model/events.py ----------
@dataclass(frozen=True)
class Event:
    event_id: str                    # f"{offering_id}-S{session_index}"
    offering_id: str
    course_id: str
    section_ids: tuple[str, ...]
    teacher_id: str
    session_index: int               # 1-based
    duration: int                    # 1 for theory / 1-credit lab; 3 for a 3-credit lab block
    audience_size: int               # sum of section sizes
    room_type: Literal["lecture", "lab"]
    course_type: Literal["lecture", "lab"]

# ---------- model/problem.py ----------
Placement = tuple[int, int]          # (start_slot, room_idx)

@dataclass(frozen=True)
class Problem:
    dataset: Dataset
    config: TimetableConfig
    events: tuple[Event, ...]
    event_by_id: dict[str, Event]
    room_ids: tuple[str, ...]
    room_index: dict[str, int]
    domains: dict[str, tuple[Placement, ...]]        # event_id -> ((start_slot, room_idx), ...)
    # ---- additive (precomputed once in build_problem) ----
    event_index: dict[str, int] = field(default_factory=dict)          # event_id -> position in `events`
    teacher_ids: tuple[str, ...] = ()
    teacher_index: dict[str, int] = field(default_factory=dict)
    section_ids: tuple[str, ...] = ()
    section_index: dict[str, int] = field(default_factory=dict)
    event_teacher: tuple[int, ...] = ()                                  # per event: teacher idx
    event_sections: tuple[tuple[int, ...], ...] = ()                     # per event: section idxs
    event_offering: tuple[int, ...] = ()                                 # per event: offering ordinal
    domain_sets: tuple[frozenset[Placement], ...] = ()                   # O(1) membership, aligned with events
    hard_rules: tuple["HardRule", ...] = ()                              # H10 hooks (default: none)
    teacher_active_days: tuple[int, ...] = ()                            # A_t used by S6
    soft_norms: dict[str, float] = field(default_factory=dict)           # static denominators for S1..S11

def build_problem(dataset: Dataset, hard_rules: tuple["HardRule", ...] = ()) -> Problem: ...

# ---------- model/solution.py ----------
@dataclass
class Solution:
    placements: list[Placement]          # aligned with problem.events
    # compare=False, repr=False: lazily built occupancy + per-entity soft tables
    _cache: "EvalCache | None" = field(default=None, compare=False, repr=False)

    def clone(self) -> "Solution": ...                    # deep-copies placements AND cache (cheap numpy copies)
    def get(self, problem: Problem, event_id: str) -> Placement: ...
    def set(self, problem: Problem, event_id: str, placement: Placement) -> None: ...  # invalidates _cache

MoveKind = Literal["relocate", "swap", "room", "day", "lab_swap"]

@dataclass(frozen=True)
class Move:
    kind: MoveKind
    event_id: str
    new_start: int | None = None          # relocate, day
    new_room_idx: int | None = None       # relocate, room, (day: optional)
    other_event_id: str | None = None     # swap, lab_swap

# ---------- constraints/evaluator.py ----------
@dataclass(frozen=True)
class CostBreakdown:
    hard_violations: int
    hard_penalty: float                   # config.hard_weight * hard_violations
    soft_raw: dict[str, float]            # "S1".."S11"
    soft_normalized: dict[str, float]     # each in [0, 1]
    soft_weighted: dict[str, float]
    total: float
    per_teacher: dict[str, float]
    per_section: dict[str, float]
    # ---- additive ----
    hard_by_type: dict[str, int] = field(default_factory=dict)   # {"H1": n, "H2": n, "H4": n, "H10": n}

def evaluate(problem: Problem, solution: Solution) -> CostBreakdown: ...
def delta(problem: Problem, solution: Solution, move: Move) -> CostBreakdown: ...
def apply_move(problem: Problem, solution: Solution, move: Move) -> Solution: ...   # pure

# ---------- model/verify.py ----------
@dataclass(frozen=True)
class Violation:
    constraint_id: str                    # "H1","H2","H4","H5","H6","H3","H8","H9","H10","STRUCT"
    event_ids: tuple[str, ...]
    slot: int | None                      # flat slot of the clash (None for non-slot violations)
    detail: str

@dataclass(frozen=True)
class VerificationReport:
    hard_violations: int
    violations: list[Violation]
    is_feasible: bool                     # True iff hard_violations == 0

def verify(problem: Problem, solution: Solution) -> VerificationReport: ...

# ---------- constraints/hard.py (H10 hook) ----------
class HardRule(Protocol):
    name: str                             # e.g. "H10_max_daily"
    def placement_ok(self, problem: Problem, event: Event, start: int, room_idx: int) -> bool: ...
        # domain-level filter; return True if the rule does not forbid this placement
    def violations(self, problem: Problem, placements: list[Placement]) -> list[Violation]: ...
        # counted rule; return [] if the rule is purely a domain filter
```

---

## 5. Event Expansion (`timetabler/model/events.py`)

- Iterate offerings **sorted by `offering_id`**; for each, iterate `course.session_lengths` in order (`"1+1+1" -> [1,1,1]`, `"3" -> [3]`).
- One `Event` per session: `event_id = f"{offering_id}-S{k}"` with `k` starting at 1.
- `section_ids` = `tuple(offering.section_ids)` (shared electives carry all sections in **one** event per session).
- `audience_size = sum(sections[s].size for s in offering.section_ids)`.
- `room_type == course_type == course.type` (kept as two fields so a future "lecture in lab" rule is a data change, not a schema change).
- Expected sizes: `data/base` -> **255 events** (75 theory x 3 + 30 labs x 1). `scaled_50` and `scaled_150` sizes are computed, not hard-coded, and logged by `problem_stats`.
- Events must never be reordered after construction: `Solution.placements[i]` is aligned with `problem.events[i]` forever.

---

## 6. Domain Filtering (`timetabler/model/domain.py`)

A placement `(start_slot, room_idx)` is legal for event `e` iff **all** of these hold (check cheapest first, but record per-filter removal counts for diagnostics):

1. **Day boundary:** `period(start) + duration <= slots_per_day` (event stays within one day; also guarantees H9 for 3-slot labs).
2. **Teacher availability (H3/H7):** for every occupied flat slot `s` in `[start, start+duration)`, `dataset.status_for(teacher_id, s) != "blocked"`.
3. **Room type (H6):** `room.type == event.room_type`.
4. **Room capacity (H5):** `room.capacity >= event.audience_size`.
5. **Room closures:** no occupied slot is in `room.closed_slots`.
6. **Friday break:** if `config.friday_break_is_hard`, no occupied slot is in `config.friday_break_slots`.
   - `reserved_blocks` are **not** filtered (soft S9, decision D1).
7. **H10 hooks:** every `HardRule.placement_ok(...)` returns `True`.

Rules:
- Domains are stored sorted by `(start_slot, room_idx)` for determinism.
- Placement validity for multi-slot events considers **all** occupied slots (a 3-slot lab starting at period 2 is illegal if any of the three slots is blocked).
- If any event ends with an **empty domain**, `build_problem` raises `EmptyDomainError` listing every such event with its `explain_domain()` output. (`data/base`, `scaled_50`, `scaled_150` must never trigger it.)

### 6.1 Diagnostics helper (supports PRD ENG-7 and the Spec 7 error analysis)

```python
@dataclass(frozen=True)
class DomainExplanation:
    event_id: str
    total_candidates: int                   # all (start, room) pairs considered
    removed_by: dict[str, int]              # filter name -> candidates removed *when applied in order*
    removed_independently: dict[str, int]   # filter name -> candidates it would remove on its own
    remaining: int

def explain_domain(problem_or_dataset, event_id: str) -> DomainExplanation: ...
```

`removed_independently` is what answers "why couldn't this be assigned?": the filter with the largest independent removal is the bottleneck (teacher availability, room capacity, lab block, etc.).

---

## 7. Solution, Moves & Occupancy (`timetabler/model/solution.py`)

### 7.1 `EvalCache` (internal, built lazily, copied by `Solution.clone()`)

Count-based occupancy tables (counts, not booleans, so clashes are tracked):

| Table | Shape / dtype | Meaning |
| :--- | :--- | :--- |
| `teacher_occ` | `(num_teachers, total_slots)` `int16` | events teaching in that slot |
| `section_occ` | `(num_sections, total_slots)` `int16` | events attended (shared electives increment every attached section) |
| `room_occ` | `(num_rooms, total_slots)` `int16` | events hosted |

Plus the **per-entity soft contribution tables** from Section 9.2 and running totals for hard counters and every soft term. Cache invariants:
- Building the cache from placements is deterministic and independent of move history.
- After any sequence of `apply_move_inplace`/`undo_move`, `cache == fresh_cache_from_placements` (this is tested; see Section 12).
- Floating-point totals are re-synchronised from scratch every `RESYNC_EVERY = 10_000` in-place applications to prevent drift.

### 7.2 Move semantics and legality

All moves are validated by `is_legal_move(problem, solution, move) -> bool` **before** application. A move is legal only if **every resulting placement is inside its event's domain**. Clashes are allowed (they are counted violations, not illegal moves).

| Kind | Fields used | Effect |
| :--- | :--- | :--- |
| `relocate` (N1) | `event_id`, `new_start`, `new_room_idx` | Event takes `(new_start, new_room_idx)` |
| `swap` (N2) | `event_id`, `other_event_id` | Exchange **start slots**; each event keeps its own room. Requires equal `duration`. Legal iff `(other.start, own.room)` is in each event's domain |
| `room` (N3) | `event_id`, `new_room_idx` | Keep start, change room |
| `day` (N4) | `event_id`, `new_start` (same period, different day), optional `new_room_idx` | Same period on another day; room kept unless `new_room_idx` given |
| `lab_swap` (N5) | `event_id`, `other_event_id` | Same as `swap` but both events must have `duration == 3` (separate kind so Spec 4 can weight it independently) |

Pure and in-place APIs:

```python
def apply_move(problem, solution, move) -> Solution                      # returns a NEW Solution (cache updated incrementally)
def apply_move_inplace(problem, solution, move) -> "UndoToken"           # mutates; for SA inner loop
def undo_move(problem, solution, token: "UndoToken") -> None             # exact inverse of apply_move_inplace
def is_legal_move(problem, solution, move) -> bool
```

Illegal moves passed to `apply_move*` raise `IllegalMoveError` (never silently ignored).

### 7.3 `random_solution`

```python
def random_solution(problem: Problem, seed: int) -> Solution
```

Uniform random choice from each event's domain via `np.random.default_rng(seed)`. Used for the pure-random half of GA initialisation and by tests. Same seed -> identical solution.

---

## 8. Constraint Engine (`timetabler/constraints/`)

### 8.1 Hard constraints

- **By construction (never evaluated at run time, only re-checked by `verify`):** H3/H7, H5, H6, H8, H9.
- **Counted:**

| ID | Resource table | Violation count |
| :--- | :--- | :--- |
| H1 | `teacher_occ` | `sum over (t, s) of C(count, 2)` |
| H2 | `room_occ` | `sum over (r, s) of C(count, 2)` |
| H4 | `section_occ` | `sum over (sec, s) of C(count, 2)` |
| H10 | `HardRule.violations()` | `len(violations)` summed over registered rules |

- `HV = H1 + H2 + H4 + H10`. This equals the number of overlapping `(event, event, slot)` incidents **per shared resource**. A shared elective clashing with a normal class for two sections counts 2 H4 incidents per overlapping slot (one per shared section). That is intended: it matches the occupancy-table view and is what `verify` re-derives pairwise.
- A solution is accepted only when `HV == 0`.

### 8.2 Soft constraints (exact definitions)

All raw penalties are **non-negative**. Each normaliser is a **static denominator** computed once in `build_problem` (stored in `problem.soft_norms`) and chosen as a provable upper bound of the raw value, so `P̃_i ∈ [0, 1]`. If a denominator is `0`, the term is `0` (never divide by zero). "Cells" are `(event, occupied flat slot)` pairs.

| Term | Raw penalty `P_i` | Normaliser (upper bound) |
| :--- | :--- | :--- |
| **S1** idle gaps | Per section, per day: `(last_occupied_period - first_occupied_period + 1) - occupied_periods`, summed (0 on days with ≤1 occupied period). Shared electives count for every attached section | `num_sections * num_days * (slots_per_day - 2)` |
| **S2** >3 consecutive | Over every maximal run of consecutive occupied periods in a day, for **teachers and sections**: `max(0, run_len - 3)`, summed | `sum_e duration(e) * (1 + len(sections(e)))` (total teacher cells + section cells) |
| **S3** teacher preference | Sum over event cells of the per-cell cost in decision D3 | total cells `sum_e duration(e)` |
| **S4** spread sessions | Per offering with `k` sessions: `k - distinct_days_used`, summed | `sum over offerings of (k - 1)` |
| **S5** rooms / buildings | Per section: `(distinct_rooms_used - 1)` + number of **back-to-back** consecutive event pairs (same day, zero gap) whose rooms are in different buildings; summed | `sum_sections 2 * max(0, events_in_section - 1)` |
| **S6** teacher load balance | Per teacher: `sum over A_t active days of |slots(t,d) - mean_t|` (decision D4); summed | `sum_t 2 * total_slots(t) * (1 - 1/A_t)` (0 when `A_t <= 1`) |
| **S7** last-slot theory | Number of `course_type == "lecture"` events whose last occupied period is `slots_per_day - 1` | number of lecture events |
| **S8** Friday break | Number of events with ≥1 occupied slot in `friday_break_slots` | number of events |
| **S9** reserved blocks | Number of events with ≥1 occupied slot in `reserved_blocks` | number of events |
| **S10** student demands | `sum over demands: weight * violations` (decision D5) | `sum over demands: weight * max_violations` (`num_days` for first/last-slot rules; `1` for `free_day`) |
| **S11** room efficiency | `sum_e (capacity(room_e) - audience(e)) / capacity(room_e)` | number of events |

Cost, exactly as in the PRD and `CONTEXT.md`:

```text
Cost(x) = config.hard_weight * HV(x) + sum_{i=1..11} config.weights[f"S{i}"] * P̃_i(x)
```

Weights are read from `problem.config.weights` at evaluation time (never hard-coded) so Task 3 weight sweeps need **no code changes**.

### 8.3 Weight profiles (feeds GUI UI-D6 and the S1:S3 trade-off experiment)

```python
PROFILES: dict[str, dict[str, float]]   # "balanced", "student_centric", "faculty_centric" -> full S1..S11 weight dicts
def reweight(problem: Problem, weights: dict[str, float]) -> Problem
```

- `balanced` = the default weights in `TimetableConfig`.
- `student_centric` = balanced with S1, S2, S5, S7 multiplied by 1.5 and S3, S6 by 0.5.
- `faculty_centric` = balanced with S3, S6 multiplied by 1.5 and S1, S2, S5 by 0.5.
- `reweight` returns a new `Problem` that **shares** events/domains (weights do not affect domains). If the caller also changes `friday_break_is_hard`, they must call `build_problem` again (the function raises if it detects this).

### 8.4 `CostBreakdown` attribution fields

`per_teacher` and `per_section` are **diagnostic attributions** (used by Spec 6 hover details and Spec 7 fairness analytics) and need not sum to `total`:

- `per_teacher[t]` = weighted S2 (teacher runs) + S3 + S6 for `t`, plus `hard_weight *` the H1 incidents involving `t`.
- `per_section[s]` = weighted S1 + S2 (section runs) + S5 + S10 for `s`, plus `hard_weight *` the H4 incidents involving `s`.
- Test requirement: the sum of the teacher-owned weighted terms across `per_teacher` (excluding hard) equals `soft_weighted["S3"] + soft_weighted["S6"] + (teacher part of S2)` within tolerance.

---

## 9. Delta Evaluator (`timetabler/constraints/delta.py`)

### 9.1 Contract

```python
def delta(problem, solution, move) -> CostBreakdown        # full breakdown of the solution AFTER the move
def delta_total(problem, solution, move) -> DeltaResult    # cheap: no per_teacher/per_section dicts

@dataclass(frozen=True)
class DeltaResult:
    legal: bool
    d_total: float          # new_total - old_total
    d_hv: int               # new_hv - old_hv
    new_total: float
    new_hv: int
```

- `delta` and `delta_total` must **not mutate** `solution` (they may use a scratch clone or apply/undo internally, but the caller's solution and cache must be bit-identical afterwards; this is tested).
- The reference implementation is always `evaluate(problem, apply_move(problem, solution, move))`.
- Illegal moves: `delta_total` returns `legal=False` (so SA can resample cheaply); `delta` raises `IllegalMoveError`.
- **SA must use `delta_total`** in its inner loop; per-entity dicts are only built when a full `CostBreakdown` is requested.

### 9.2 Method: affected-entity recompute

Each soft term is stored in the cache as **per-entity contributions** (S1: `[section, day]`, S2: `[teacher, day]` and `[section, day]`, S3: running cell sum, S4: `[offering]`, S5: `[section]`, S6: `[teacher]`, S10: `[demand]`, S7/S8/S9/S11: running per-event contributions). For a move:

1. Determine the **affected set**: old and new slots' days; teachers, sections, rooms and offerings of every moved event.
2. Update occupancy tables for the moved events.
3. Recompute only the affected per-entity entries from the occupancy tables or from that entity's small event list (a section has ~15 events, a teacher ~10).
4. Adjust running totals by `new_entry - old_entry`; update H1/H2/H4 counts by recounting only the touched `(resource, slot)` cells.

Expected cost: `O(duration * resources_touched + events_of_affected_entities)`, independent of the total number of events.

### 9.3 Performance targets (on `data/base`, 255 events)

- Full `evaluate` in under **50 ms**.
- `delta_total` at least **5x** faster than a full `evaluate` (the test asserts 5x for CI stability; aim for 20x+). Log the measured ratio.

---

## 10. Independent Verifier (`timetabler/model/verify.py`)

`verify(problem, solution)` is the **arbiter** (PRD ENG-3). It must be written so a bug in `domain.py`, `solution.py` or `constraints/` cannot hide:

- **Import rule:** `verify.py` may import only dataclasses/typing/`itertools`, schema classes from `timetabler.data`, and the `Event`/`Problem`/`Solution` *types*. It must **not** import from `timetabler.constraints`, `timetabler.model.domain` or use `problem.domains`, `problem.domain_sets`, or `solution._cache`. (Enforced by an AST test.)
- **Checks, all from scratch with plain Python sets/dicts:**
  - `STRUCT`: `len(placements) == len(events)`; every `room_idx` in range; every start in `[0, total_slots)`.
  - `H8`: for every offering, the events present match `course.session_lengths` exactly (count and durations) and `sum(duration) == weekly_contact_slots`.
  - `H9`: events with `duration > 1` stay inside one day (no day-boundary crossing).
  - `H3/H7`: no occupied slot is `blocked` for the teacher, using `dataset` directly.
  - `H5`: `room.capacity >= audience_size`, recomputed from `dataset.sections`.
  - `H6`: `room.type == course.type`.
  - Room closures and (if hard) the Friday break.
  - `H1/H2/H4`: **pairwise** over all event pairs (O(E²) is fine: ~32k pairs on base); for each overlapping pair, one violation record per overlapping slot **per shared resource**, matching decision D8.
  - `H10`: every registered `HardRule.violations(...)`.
- Each `Violation` carries `constraint_id`, the exact `event_ids`, and the flat `slot` for clashes.
- `hard_violations = len(violations)`; `is_feasible = (hard_violations == 0)`.
- **Agreement rule:** on every test fixture and every random solution, `verify(...).hard_violations == evaluate(...).hard_violations` when the solution is domain-legal; when it is not (hand-built), `verify` reports the extra by-construction violations and `evaluate` is not required to.
- Later specs must call `verify` before labelling any timetable "final" or exporting it.

---

## 11. Solver-Support API (used by Specs 3, 4, 5)

```python
# constraints/moves.py
def conflict_events(problem, solution) -> list[int]
    # indices of events involved in any H1/H2/H4/H10 incident; deterministic (sorted ascending)

def clash_count_for(problem, solution, event_idx: int, placement: Placement) -> int
    # number of H1/H2/H4 incidents event `event_idx` WOULD have at `placement`, ignoring itself;
    # O(duration * (1 + sections)) on the occupancy tables. Basis of min-conflicts repair (GA) and
    # conflict-biased moves (SA).

def sample_legal_move(problem, solution, rng, kind: MoveKind, event_idx: int | None = None) -> Move | None
    # returns a legal move of that kind or None after a bounded number of attempts (default 20)

# model/problem.py
def problem_stats(problem) -> dict[str, Any]
    # |E|, min/mean/max |D_e|, log10(prod |D_e|) (search-space estimate for the report),
    # per-room-type: demanded cells vs capacity cells (and vs capacity restricted to capacity>=50 rooms),
    # per-event "domain tightness" histogram, number of shared-elective events, number of 3-slot lab events

# model/domain.py
def most_constrained_order(problem) -> list[int]
    # event indices sorted by (|D_e| ascending, -duration, -audience_size, event_id) for constructive heuristics
```

All sampling functions take an explicit `rng` (`random.Random` or `np.random.Generator`) created by the caller from the seed. No function in `model/` or `constraints/` creates unseeded randomness.

---

## 12. Tests (`tests/conftest.py`, `tests/test_constraints.py`, `tests/test_no_global_random.py`)

### 12.1 Fixtures

- **`tiny_dataset`:** hand-built `Dataset` (3 teachers, 2 sections of size 25 and 50, 2 lecture rooms with capacities 30 and 55, 1 lab room, ~6 offerings including one shared elective and one 3-credit lab) with a known valid timetable and known violations. No randomness.
- **`base_problem`, `scaled50_problem`, `scaled150_problem`:** `build_problem(load_dataset("data/...")[0])` (session-scoped, built once).

### 12.2 Required tests

1. **Expansion:** `tiny_dataset` yields the expected events/ids/durations; `data/base` yields exactly **255** events; shared elective gives one event per session with combined `audience_size`.
2. **Determinism:** `build_problem` twice on the same dataset -> identical events, order, domains (compare a SHA-256 fingerprint of events + domains). `random_solution(seed)` twice -> identical; different seeds -> different.
3. **Domains:** every domain on base, `scaled_50`, `scaled_150` is non-empty; 3-slot lab domains contain no start with `period > slots_per_day - 3`; blocked-teacher slots never appear; a placement in a room with `closed_slots` never appears; `friday_break_is_hard=True` removes break-slot placements while `False` keeps them; `reserved_blocks` never filter.
4. **`explain_domain`:** on a constructed event whose only compatible room is too small, `removed_independently["capacity"]` equals the full candidate count; `EmptyDomainError` is raised and names the event.
5. **Hand-built hard violations (ENG-6):** one fixture each for **H1, H2, H4** (including a shared-elective H4 involving both attached sections); `evaluate` and `verify` both report the exact count, and `verify` reports the correct `event_ids` and flat `slot`. A fully valid hand-built timetable gives `hard_violations == 0` in both.
6. **Verifier independence:** hand-built placements that **violate by-construction constraints** (blocked teacher slot, room too small, lab in lecture room, lab crossing a day boundary, wrong event count) are flagged by `verify` with the right `constraint_id`s. An AST test confirms `verify.py` imports nothing from `timetabler.constraints` or `model.domain`.
7. **Soft micro-cases (exact numbers):** one tiny timetable per term with hand-computed raw values: S1 (gap of 2 -> 2), S2 (run of 4 -> 1, teacher and section counted separately), S3 (avoid cell; preferred cell; teacher with no preferences adds 0), S4 (3 sessions on 2 days -> 1), S5 (two rooms in different buildings back-to-back), S6 (loads 3/0/1 over 3 active days), S7, S8, S9, S10 (all three rule types + `free_day` with and without `target_day`), S11 (25-student section in a 50-seat room).
8. **Soft invariants:** over >= 200 random solutions (base and scaled), every raw value is finite and `>= 0`, every normalised value is in `[0, 1]`, `total == hard_penalty + sum(soft_weighted.values())` within 1e-9.
9. **Weights:** doubling `S1` in `config.weights` doubles `soft_weighted["S1"]` with identical raw/normalised values; `reweight` shares events/domains; profiles contain all 11 keys.
10. **Delta vs full (core test):** for **each move kind**, >= 500 random legal moves on a random solution **and** >= 500 on a near-feasible solution: `delta(...)` equals `evaluate(apply_move(...))` for `hard_violations`, `hard_by_type`, every `soft_raw[Si]`, and `total` within `1e-9` absolute/relative; `delta_total` agrees with `delta`; the input solution and its cache are unchanged afterwards (bit-for-bit placements, cache equals a freshly built one).
11. **Chained in-place moves:** 5,000 random legal `apply_move_inplace` calls, with ~30% randomly undone via `undo_move`; at checkpoints every 500 steps the cache equals a fresh rebuild and the running totals match `evaluate` within 1e-9. Covers the periodic `RESYNC_EVERY` path.
12. **Illegal moves:** a move outside the domain makes `is_legal_move` return `False`, `delta_total` return `legal=False`, and `apply_move` / `delta` raise `IllegalMoveError`.
13. **Support helpers:** `conflict_events` returns exactly the events in a hand-built clash; `clash_count_for` equals the HV difference observed by moving the event there (full recompute); `most_constrained_order` is deterministic and tie-broken by `event_id`.
14. **H10 hook:** a trivial test `HardRule` (domain filter + counted violation) changes domains and HV as expected; with `hard_rules=()` (default), results are identical to the no-hook run.
15. **Performance smoke:** full `evaluate` on base under 50 ms (warn, don't fail, on slow CI); `delta_total` >= 5x faster than `evaluate` (fail if not).
16. **`tests/test_no_global_random.py`:** AST scan of `timetabler/model/` and `timetabler/constraints/` fails on any call to `random.random/randint/choice/shuffle/seed...` or `numpy.random.<function>(...)` that is not `default_rng` / `Generator` / `random.Random(...)` construction.
17. **Feasibility witness (risk check, test-only helper):** a short greedy-plus-min-conflicts routine in `tests/helpers.py` (uses only `most_constrained_order`, `clash_count_for`, `delta_total`; <= 60 s budget, seeded) reaches `HV == 0` on `data/base`. If it cannot, report the lecture-room tightness (`problem_stats`) back to Spec 1; the fix is a generator change (for example, one more lecture room), not a solver change.

---

## 13. Acceptance Criteria

1. `build_problem(load_dataset("data/base")[0])` is deterministic and returns **255 events**, every event with a non-empty domain; the same holds for `data/scaled_50` and `data/scaled_150`.
2. `evaluate` returns `hard_violations == 0` for a hand-built valid timetable and the exact violation counts for hand-built H1, H2 and H4 timetables (including shared electives).
3. `verify` catches H1, H2 and H4 with the correct `event_ids` and `slot`, **and** independently catches by-construction violations (H3/H7, H5, H6, H8, H9); it agrees with `evaluate(...).hard_violations` on all fixtures.
4. `delta` matches `evaluate(apply_move(...))` within `1e-9` for **every** move kind, on random and near-feasible solutions, and chained in-place apply/undo never drifts the cache.
5. All soft terms are finite and non-negative before weighting and normalised to `[0, 1]`; `total == hard_penalty + sum(weighted)`.
6. Weights come from `config.weights` / `config.hard_weight` at evaluation time; `PROFILES` and `reweight` work without rebuilding domains.
7. `delta_total` is at least 5x faster than `evaluate` on `data/base`; `evaluate` runs in under 50 ms on base.
8. The feasibility witness (test 17) reaches `HV == 0` on `data/base`, or a documented finding is returned to Spec 1.
9. No forbidden solver imports; no unseeded randomness (`test_no_forbidden_imports.py` and `test_no_global_random.py` pass); `verify.py` import rule test passes.
10. `pytest` passes the full suite (Spec 1 tests plus `tests/test_constraints.py`).
11. Every public function has a docstring explaining **why** the design choice was made (viva readiness).

---

## 14. Suggested Implementation Order

1. `model/events.py` + `model/problem.py`: expansion, index maps, `soft_norms`, `teacher_active_days`; tests 1, 2.
2. `model/domain.py`: precompute + `explain_domain` + `EmptyDomainError`; tests 3, 4.
3. `model/verify.py` **before** the evaluator: independent checker with brute-force pairs; tests 5, 6. (This becomes the oracle for everything after.)
4. `model/solution.py`: `Solution`, `Move`, `EvalCache`, `apply_move(_inplace)`, `undo_move`, `random_solution`; tests 12 (partly), 11 (structure only).
5. `constraints/hard.py` + `constraints/soft.py`: per-entity raw terms; test 7.
6. `constraints/evaluator.py`: normalisation, weights, `CostBreakdown`, `PROFILES`; tests 8, 9, verify-vs-evaluate agreement.
7. `constraints/delta.py`: affected-entity recompute + `delta_total`; tests 10, 11, 15.
8. `constraints/moves.py`: `conflict_events`, `clash_count_for`, `sample_legal_move`, `most_constrained_order`; tests 13, 14.
9. Feasibility witness helper and test 17; update `README.md` and `CONTEXT.md` §8 with the final interface notes and the decisions D1–D9.

---

## 15. Handoff Notes for Specs 3–5

- **Spec 3 (GA):** genes are `solution.placements[i]`; crossover must keep children in-domain (use `problem.domain_sets`); use `clash_count_for` for min-conflicts repair; fitness uses `evaluate`/`delta_total`; initial population uses `most_constrained_order` + `random_solution`.
- **Spec 4 (SA):** state is a `Solution` with cache; inner loop = `sample_legal_move` -> `delta_total` -> `apply_move_inplace` / discard; conflict-biased selection uses `conflict_events`; call `verify` once at the end.
- **Spec 5 (Repair):** disruptions modify `teacher availability` / `room.closed_slots` on a copy of the `Dataset`, then `build_problem` is rebuilt (acceptable: domain build is fast); events keep the same ids and order, so a pre-disruption `Solution` can be mapped by `event_id`; the perturbation term `λ·Σδ(e)` lives in Spec 5, **not** in `evaluate`.
- **Spec 6 (GUI):** all violation highlighting, validity badges and per-event penalty tooltips read from `verify`, `evaluate` and `CostBreakdown`. No constraint logic in `app/`.
- **Spec 7 (Experiments):** use `hard_by_type`, `soft_raw`, `soft_weighted`, `per_teacher`, `per_section` for E7 error analysis and fairness reports; `problem_stats` supplies the search-space estimate for the report.

---

## 16. Known Risks (read before starting)

| Risk | Why it matters | Mitigation in this spec |
| :--- | :--- | :--- |
| Base lecture-room utilisation is 93.8% (Spec 1 snapshot) and the capacity-55 sub-pool is probably tighter | HV = 0 may be very hard or impossible once the Friday break or reserved blocks are made hard | `problem_stats` per-class pressure; test 17 witness; fallback = generator change in Spec 1 |
| Delta drift | A tiny mismatch silently biases SA acceptance and GA fitness | Test 10/11, periodic `RESYNC_EVERY`, evaluate-as-oracle |
| `verify` sharing a bug with `domain.py` | A wrong domain would make an invalid timetable look valid | `verify` recomputes legality from `Dataset` directly; AST import test |
| Scope creep into solver logic | Delays the exit gate | Non-goals in Section 1; constructive heuristic stays in Spec 3 |
