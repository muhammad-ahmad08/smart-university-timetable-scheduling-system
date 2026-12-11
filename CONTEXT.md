# CONTEXT.md — Intelligent University Timetable Scheduling (CCP)

> **Purpose:** Single source of truth for developers and AI coding assistants working on this repository. Read this before implementing any module.

---

## 1. Project Identity & Academic Context
- **Course:** Artificial Intelligence (BSCS-5), Department of Computer Science, Bahria University, Lahore Campus.
- **Assignment:** Complex Computing Problem (CCP) — Automated University Timetable Scheduling.
- **Team & Timeline:** 3–4 students, 3-week sprint.
- **Core Objective:** Design, implement from scratch, and compare two metaheuristic AI solvers (**Genetic Algorithm** and **Simulated Annealing**) to schedule courses, sections, teachers, and rooms into weekly time slots with **zero hard-constraint violations** and minimal soft-constraint penalties.

---

## 2. Hard Guardrails (Non-Negotiable Rules)
1. **No Off-the-Shelf Solvers:** Core search logic for GA, SA, and Repair **must be written from scratch** in pure Python / NumPy.
   - **Allowed libraries:** `numpy`, `pandas`, `pydantic`, `streamlit`, `plotly`, `matplotlib`, `pytest`, `scipy` (for statistical tests in experiments only).
   - **Forbidden imports in `timetabler/`:** `ortools`, `pulp`, `deap`, `pymoo`, `simanneal`, `python-constraint`, `optuna`, `z3`, `cvxpy`, or any external optimization/timetabling package. (Enforced via `tests/test_no_forbidden_imports.py`.)
2. **Determinism:** Every stochastic function (dataset generation, initialization, GA, SA, repair) **must** accept an explicit integer `seed` and route all randomness through a local `random.Random(seed)`, `np.random.default_rng(seed)`, or streams spawned from `np.random.SeedSequence(seed)`. Never call global `random.*` or `np.random.*` without a seed.
3. **Single Source of Truth for Evaluation:** GA, SA, Repair, and the GUI must all evaluate solutions using the exact same `Problem` model and `evaluate(problem, solution)` function.
4. **UI Separation:** Zero algorithm or constraint logic inside `app/` (Streamlit). The GUI only calls public functions exposed by `timetabler/`.

---

## 3. Repository Structure

```text
repo/
├── CONTEXT.md                  # You are here
├── README.md                   # Setup, run instructions, and single-command reproduction
├── requirements.txt            # Core and GUI dependency ranges
├── data/
│   ├── base/                   # Default dataset (≥101 courses, ≥16 sections, ≥35 teachers, 8 rooms, 5 labs)
│   ├── scaled_50/              # 50% scaled dataset for scalability tests
│   ├── scaled_150/             # 150% scaled dataset for scalability tests
│   └── data_description.md     # Schema & anonymization documentation
├── docs/
│   └── decisions.md            # Logged answers from Student Advisor Mr. Haroon
├── timetabler/
│   ├── __init__.py
│   ├── data/                   # Spec 1: Schemas, CSV loader, validator, synthetic generator, scaler
│   ├── model/                  # Spec 2: Event expansion, domain precomputation, Solution & occupancy tables
│   ├── constraints/            # Spec 2: H1–H10, S1–S11, CostBreakdown, delta evaluator, verify()
│   ├── solvers/
│   │   ├── common.py           # Spec 3: shared types, budgets, seed streams, numpy mirrors
│   │   ├── constructive.py     # Spec 3: seeded greedy construction / initial population
│   │   ├── ga_operators.py     # Spec 3: selection, crossover, mutation, repair, diversity
│   │   ├── ga.py               # Spec 3: Genetic Algorithm driver
│   │   └── sa.py               # Spec 4: Simulated Annealing
│   ├── repair/                 # Spec 5: 3-tier dynamic re-scheduling engine
│   └── experiments/            # Spec 6 registry/fairness; Spec 7 extends with E1–E9 runner
├── app/
│   ├── Home.py                 # Spec 6 Streamlit entry point
│   ├── pages/                  # Data, Solve, View/Export, Re-schedule, Analytics
│   ├── services/               # UI-independent, testable page services
│   └── components.py           # Shared widgets + audited escaped grid renderer
├── .streamlit/config.toml      # Upload cap, theme, usage-statistics setting
├── scripts/
│   └── profile_ga.py           # Manual GA profiling (not a pytest test)
├── runs/                       # Saved JSON run logs, CSV histories, and exported timetables
└── tests/
    ├── test_no_forbidden_imports.py
    ├── test_loader.py
    ├── test_constraints.py
    ├── test_solvers.py
    └── test_repair.py
```

---

## 4. Core Domain Concepts & Frozen Interfaces

### 4.1 Time & Event Representation
- **Weekly Grid:** Configured via `config.json` (default: `5` days × `6` slots/day = `30` slots/week; flat slot index `0..29` where `day = slot // slots_per_day` and `period = slot % slots_per_day`).
- **Event (`Event`):** The atomic unit of scheduling.
  - A 3-credit theory course with pattern `1+1+1` expands into **3 separate Events**, each with `duration = 1`.
  - A 3-credit lab course expands into **1 single Event** with `duration = 3` (guarantees consecutive slots by construction).
  - A shared elective offered to multiple sections becomes **1 Event** with `section_ids = ["SEC-A", "SEC-B"]` and combined `audience_size`.
- **Precomputed Domain (`D_e`):** For every event `e`, `problem.domains[e]` is a pre-filtered list of valid `(start_slot, room_idx)` tuples that already satisfy teacher availability, room type, room capacity, single-day boundaries, and hard break windows.

### 4.2 Shared Solver Signature
Both `ga.solve(...)` and `sa.solve(...)` must implement the exact same signature:
```python
def solve(
    problem: Problem,
    params: dict[str, Any],
    seed: int,
    callback: Callable[[ProgressEvent], bool] | None = None,
) -> SolveResult:
```
*(Note: If `callback` returns `False`, the solver terminates gracefully and returns the best solution found so far—used for the GUI "Stop" button.)*

---

## 5. Constraint Summary & Objective Function

### 5.1 Hard Constraints (`HV(x) = 0` required for a valid timetable)

| ID | Rule | Enforcement Mechanism |
| :--- | :--- | :--- |
| **H1** | Teacher clash: No teacher teaches two events at the same time | Counted violation (penalized & repaired) |
| **H2** | Room clash: No room hosts two events at the same time | Counted violation (penalized & repaired) |
| **H3 / H7** | Teacher availability: Respect admin, MS/PhD, consultancy & part-time blocks | **By construction** (Domain filter) |
| **H4** | Section clash: No section (including shared electives) attends two events at once | Counted violation (penalized & repaired) |
| **H5** | Room capacity ≥ combined section size (25 or 50) | **By construction** (Domain filter) |
| **H6** | Room type match: Labs in lab rooms; theory never in lab rooms | **By construction** (Domain filter) |
| **H8** | Weekly contact hours: Every course gets exact required slots | **By construction** (Event expansion) |
| **H9** | Consecutive labs: 3-credit labs occupy 3 consecutive slots in one day | **By construction** (`duration = 3`) |
| **H10** | Custom departmental rules from Student Advisor Mr. Haroon | Pluggable rule hook |

### 5.2 Soft Constraints (Normalized `P̃_i(x) ∈ [0, 1]`, weighted by `w_i`)
- **S1 (`w=10`):** Minimize idle gaps between first and last class per section per day.
- **S2 (`w=8`):** Penalize > 3 consecutive slots for any teacher or section.
- **S3 (`w=8`):** Honor teacher time preferences (`avoid` penalized, `preferred` rewarded).
- **S4 (`w=5`):** Spread multi-session courses across distinct days.
- **S5 (`w=4`):** Minimize distinct rooms and building transitions per section.
- **S6 (`w=5`):** Balance teacher daily workload: $\sum_{t} \sum_{d} |\text{slots}(t, d) - \overline{\text{slots}}(t)|$.
- **S7 (`w=2`):** Avoid scheduling theory events in the last slot of the day.
- **S8 (`w=20`):** Friday prayer break window (configurable as soft penalty or promoted to hard domain filter).
- **S9 (`w=15`):** Avoid departmental CSP hours / reserved weekly event blocks.
- **S10 (`w=6`):** Accommodate student demands from `student_demands.csv`.
- **S11 (`w=2`):** Room utilization efficiency (penalize placing 25-student sections in 50-seat rooms).

### 5.3 Scalar Cost Formula
$$\text{Cost}(x) = W_H \cdot \text{HV}(x) + \sum_{i=1}^{11} w_i \cdot \tilde{P}_i(x), \quad W_H = 1000$$

---

## 6. Coding Conventions & Quality Standards
- **Python Version:** Python 3.11+ with full type annotations (`from __future__ import annotations`).
- **Naming:** `snake_case` for functions/variables/modules, `PascalCase` for classes/dataclasses, `UPPER_SNAKE_CASE` for constants.
- **Verification:** Before any timetable is exported or marked final in the UI, `verify(problem, solution)` must run a full, non-incremental check from scratch and confirm `hard_violations == 0`.
- **Viva Readiness:** Keep algorithmic functions modular, readable, and well-documented with docstrings explaining *why* design choices were made (all team members will be questioned on any file during the viva).

---

## 7. Spec Roadmap Reference
1. **Spec 1:** Data Models, Synthetic Dataset Generator & Multi-Pass Validation Loader — **complete**
2. **Spec 2:** Event Expansion, Domain Filtering, Constraint Engine & Delta Evaluator — **complete**
3. **Spec 3:** Genetic Algorithm (GA) Solver — **complete**
4. **Spec 4:** Simulated Annealing (SA) Solver — **complete**
5. **Spec 5:** Dynamic Re-Scheduling (3-Tier Repair) Engine
6. **Spec 6:** Streamlit Web GUI (5-Page App) — **complete**
7. **Spec 7:** Automated Experimentation, Benchmarking & Report Asset Pipeline

---

## 8. Implementation Status & Spec 2 Handoff

### 8.1 Spec 1 — complete (data layer)

Implemented under `timetabler/data/`:

| File | Responsibility |
| :--- | :--- |
| `schemas.py` | Frozen Pydantic v2 models: `TimetableConfig`, `Course`, `Section`, `Teacher`, `TeacherAvailability`, `Room`, `Offering`, `StudentDemand`, `ValidationIssue`, `ValidationReport`, `Dataset`. |
| `loader.py` | `load_dataset(source) -> (Dataset \| None, ValidationReport)` for directories and ZIPs. Three passes: normalise/parse, structural checks, feasibility checks. Reports every issue without short-circuiting. |
| `generator.py` | Deterministic `generate_base_dataset(seed=42)`, `scale_dataset(base, factor, seed=42)`, and the `python -m timetabler.data.generator` CLI. |
| `exporter.py` | Deterministic CSV/JSON export and Markdown dataset descriptions. |
| `__init__.py` | Public API. `generate_base_dataset` / `scale_dataset` are lazy-imported so the module CLI does not warn under `runpy`. |

Public API:

```python
from timetabler.data import (
    Dataset,
    load_dataset,
    generate_base_dataset,
    scale_dataset,
    export_dataset,
)
```

Generated artifacts (already committed):

```text
data/
├── base/          # 105 courses, 16 sections, 36 teachers, 13 rooms, 105 offerings
├── scaled_50/     # 53 courses, 8 sections, 18 teachers, 7 rooms, 53 offerings
├── scaled_150/    # 158 courses, 24 sections, 54 teachers, 20 rooms, 158 offerings
└── data_description.md
```

Validation snapshot:

- `data/base`: `error_count == 0`, overall utilisation **73.1%**, one expected `W_HIGH_UTILIZATION` warning for lecture rooms (93.8%).
- `data/scaled_50`: `error_count == 0`, overall utilisation **69.0%**.
- `data/scaled_150`: `error_count == 0`, overall utilisation **71.7%**.
- `pytest`: **7 passed** (forbidden imports, five-defect loader, dirty normalisation, generator/scaler, determinism, ZIP round-trip, CLI).

Important Spec 1 facts Spec 2 must rely on:

- `Dataset.availability` is **dense**: every `(teacher_id, flat_slot)` pair exists and defaults to `"available"`; only non-default rows are written to CSV.
- `Course.session_lengths` parses `session_pattern` (`"1+1+1" -> [1, 1, 1]`, `"3" -> [3]`).
- `Offering.section_ids` may contain several sections; the audience is the **sum** of those section sizes.
- `Room.closed_slots` uses flat weekly slot indices (`0..config.total_slots-1`).
- `TimetableConfig.flat_slot(day, period)` / `day_period(flat_slot)` are the canonical conversions.
- `Dataset.status_for(teacher_id, flat_slot)` returns the availability status with the correct default.
- `load_dataset` returns `None` whenever any `ERROR` exists; warnings and infos do not block loading.
- `data/base` is guaranteed to load with `error_count == 0`; the lecture-room warning is expected and must not be treated as infeasibility.

### 8.2 Spec 2 — implementation: Event Expansion, Domain Filtering, Constraint Engine & Delta Evaluator

**Goal:** turn a validated `Dataset` into a deterministic `Problem`, provide one shared `Solution` representation, one shared `evaluate(problem, solution)` cost function, an incremental `delta` evaluator, and an independent `verify(problem, solution)` checker. GA, SA, repair and the GUI must all use these same interfaces.

Suggested module layout:

```text
timetabler/model/
├── __init__.py
├── events.py          # Event expansion
├── problem.py         # Problem, build_problem(), room indexing
├── domain.py          # Per-event legal (start_slot, room_idx) domains
├── solution.py        # Solution, Move, occupancy tables, apply/undo
└── verify.py          # Independent full verification

timetabler/constraints/
├── __init__.py
├── hard.py            # H1, H2, H4 counters + H10 rule hook
├── soft.py            # S1–S11 raw penalties
├── evaluator.py       # CostBreakdown, evaluate(), normalisation, weights
└── delta.py           # Incremental move evaluation

tests/
└── test_constraints.py
```

#### Frozen Spec 2 interfaces

Keep these names/signatures stable unless every caller and test is updated.

```python
from dataclasses import dataclass
from typing import Any, Literal

@dataclass(frozen=True)
class Event:
    event_id: str
    offering_id: str
    course_id: str
    section_ids: tuple[str, ...]
    teacher_id: str
    session_index: int
    duration: int              # 1 for theory / 1-credit lab, 3 for a 3-credit lab
    audience_size: int         # sum of section sizes
    room_type: Literal["lecture", "lab"]
    course_type: Literal["lecture", "lab"]

@dataclass(frozen=True)
class Problem:
    dataset: Dataset
    config: TimetableConfig
    events: tuple[Event, ...]
    event_by_id: dict[str, Event]
    room_ids: tuple[str, ...]
    room_index: dict[str, int]
    domains: dict[str, tuple[tuple[int, int], ...]]  # event_id -> ((start_slot, room_idx), ...)

def build_problem(dataset: Dataset) -> Problem: ...

@dataclass
class Solution:
    placements: list[tuple[int, int]]  # aligned with problem.events: (start_slot, room_idx)
    # helpers: clone(), get(event_id), set(event_id, placement)

@dataclass(frozen=True)
class CostBreakdown:
    hard_violations: int
    hard_penalty: float
    soft_raw: dict[str, float]
    soft_normalized: dict[str, float]
    soft_weighted: dict[str, float]
    total: float
    per_teacher: dict[str, float]
    per_section: dict[str, float]

def evaluate(problem: Problem, solution: Solution) -> CostBreakdown: ...
def delta(problem: Problem, solution: Solution, move: "Move") -> CostBreakdown: ...
def apply_move(problem: Problem, solution: Solution, move: "Move") -> Solution: ...
def verify(problem: Problem, solution: Solution) -> "VerificationReport": ...
```

`Move` should cover the PRD neighbourhood: relocate, swap, room-only, day move, lab-block swap. A frozen dataclass with `kind`, `event_id`, optional `new_start`, optional `new_room_idx`, and optional `other_event_id` is sufficient.

`VerificationReport` should contain `hard_violations`, a list of typed violations (constraint id, event ids, slot), and `is_feasible`.

#### Event expansion rules

- Iterate offerings in deterministic `offering_id` order; iterate `course.session_lengths` in order.
- Event id: `f"{offering_id}-S{session_index}"`.
- Theory `1+1+1` -> 3 events, each `duration=1`.
- 3-credit lab `3` -> 1 event, `duration=3`.
- 1-credit lab `1` -> 1 event, `duration=1`.
- Shared elective -> one event per session with all `offering.section_ids` attached and `audience_size = sum(section.size)`.
- `build_problem` must be deterministic: same `Dataset` -> same events, same order, same domains.

Expected base size: **255 events** = 75 theory courses × 3 sessions + 30 lab courses × 1 event.

#### Domain filtering rules

For each event, a `(start_slot, room_idx)` pair is legal only if all of the following hold:

1. `start_period + duration <= config.slots_per_day` (the event stays inside one day).
2. For every occupied flat slot, the teacher status is not `"blocked"`.
3. The room type matches the event type (`lecture` / `lab`).
4. `room.capacity >= event.audience_size`.
5. For every occupied flat slot, the room is not in `room.closed_slots`.
6. If `config.friday_break_is_hard`, no occupied slot is in `config.friday_break_slots`.
7. Any hard `H10` rule hook (if configured) accepts the placement.

`reserved_blocks` are **soft S9 by default** (see Section 5.2). Do not filter them in Spec 2 unless `TimetableConfig` is extended with an explicit hard flag. The Spec 1 lab-block pre-check currently treats them as hard for a conservative feasibility warning. Final assumption (no advisor meeting): `reserved_blocks` is empty, so S9 is constant 0; adding CSP hours would require regenerating `data/` and re-running the experiments.

Domains must be precomputed and deterministic. If any event has an empty domain on `data/base`, that is a bug or a data problem and should be reported with the filters that removed all candidates.

#### Hard constraints

- **By construction:** H3/H7 (teacher availability), H5 (capacity), H6 (room type), H8 (contact hours), H9 (3-slot lab block and day boundary).
- **Counted:** H1 teacher clash, H2 room clash, H4 section clash, plus pluggable H10.
- `HV(x)` = number of overlapping `(event, event, slot)` incidents for H1/H2/H4/H10. Define the counting rule once and use it in both `evaluate` and `verify`.
- A solution is accepted only when `HV(x) == 0`.

#### Soft constraints

Implement S1–S11 exactly as named in Section 5.2. Each term returns a non-negative raw penalty and a normalised value in `[0, 1]`. Suggested normalisers (document the final choice in code):

| Term | Raw penalty | Normaliser |
| :--- | :--- | :--- |
| S1 | Sum of idle slots between first and last class per section per day | `num_sections * num_days * (slots_per_day - 1)` |
| S2 | Sum of `max(0, run_length - 3)` over teacher/section runs | Total occupied event-slot cells |
| S3 | Avoid-slot occurrences + non-honoured preferred slots | Total event-slot occurrences |
| S4 | Same-day session pairs per multi-session offering | Total session pairs |
| S5 | Distinct-room excess + building transitions per section | Total events |
| S6 | `sum(abs(slots(t, d) - mean_t))` | `num_teachers * num_days * max_daily_slots` |
| S7 | Theory events ending in the last period | Total theory events |
| S8 | Events overlapping `friday_break_slots` | Total events |
| S9 | Events overlapping `reserved_blocks` | Total events |
| S10 | Weighted `student_demands` violations | Sum of demand weights |
| S11 | `sum((capacity - audience) / capacity)` | Total events |

Cost:

```text
Cost(x) = config.hard_weight * HV(x) + sum_i config.weights[f"S{i}"] * P_i_tilde(x)
```

`CostBreakdown` must expose raw, normalised and weighted values so the GUI and experiment reports can show why a timetable is expensive.

#### Delta evaluator and occupancy tables

- Maintain per-teacher, per-section and per-room slot occupancy so a move can be checked in O(1)–O(small).
- `delta` must update only the terms affected by the move and return a `CostBreakdown` for the resulting solution.
- The reference implementation is always `evaluate(problem, apply_move(problem, solution, move))`.
- Tests must compare `delta` against the full recompute on random legal moves; allow only floating-point tolerance.
- `apply_move` must be pure (return a new solution or clone-and-mutate) so GA/SA can compare candidates safely.

#### `verify(problem, solution)`

- Full, non-incremental check from scratch; do not reuse occupancy tables or cached costs.
- Re-check domain membership, H1, H2, H4, H5, H6, H8, H9, and H10.
- Return `hard_violations == 0` and `is_feasible == True` only when the timetable is genuinely valid.
- `verify` must agree with `evaluate(...).hard_violations` on all test fixtures.
- Export/finalisation in later specs must call `verify` before labelling a timetable "final".

#### Acceptance criteria for Spec 2

1. `build_problem(load_dataset("data/base")[0])` is deterministic and produces 255 events with non-empty domains.
2. `evaluate` returns `hard_violations == 0` for a hand-built valid timetable.
3. `verify` catches hand-built H1, H2 and H4 violations and reports the correct event ids/slots.
4. `delta` matches `evaluate(apply_move(...))` for every move kind within tolerance.
5. All soft terms are finite, non-negative before weighting, and normalised to `[0, 1]`.
6. No forbidden solver imports; all randomness remains seeded.
7. `pytest` includes `tests/test_constraints.py` and passes.

#### Suggested implementation order

1. `model/events.py` + `model/problem.py` — deterministic event expansion and room indexing.
2. `model/domain.py` — precompute domains and expose a diagnostic helper listing why candidates were removed.
3. `model/solution.py` — `Solution`, `Move`, occupancy tables, apply/undo.
4. `constraints/hard.py` + `constraints/soft.py` — raw H1/H2/H4 and S1–S11.
5. `constraints/evaluator.py` — normalisation, weights, `CostBreakdown`, `evaluate`.
6. `constraints/delta.py` — incremental move evaluation.
7. `model/verify.py` — independent full checker.
8. `tests/test_constraints.py` — hand-built violations, domain checks, delta-vs-full, verify-vs-evaluate.

#### Resolved decisions for Spec 2

- The decisions are resolved by `specs/spec_2_model_constraints.md` D1–D9 and
  should be treated as authoritative: reserved blocks are soft; Friday break
  follows `friday_break_is_hard`; S3/S6/S10 use the definitions in that spec;
  room placements use integer indices; sessions are 1-based; H1/H2/H4 count
  pair incidents per resource and slot; max daily slots is optional H10.

### 8.3 Spec 2 implementation snapshot

- Implemented: deterministic events and indexing, domain filtering/diagnostics,
  solution/move APIs, occupancy tables, H1/H2/H4/H10 evaluation, S1–S11,
  weight profiles, random initialization, support helpers, and an independent
  verifier. `delta`/`delta_total` use affected-entity recomputation; the full
  oracle is retained as `_delta_reference` (custom H10 hooks use that fallback).
- The seeded greedy/min-conflicts witness reaches `HV == 0` on `data/base`.
  Acceptance tests cover all five move kinds on random and near-feasible
  solutions, plus 5,000 chained in-place moves with undo/cache checks every 500.
- The local base-dataset performance smoke measures `evaluate` and checks that
  `delta_total` is at least 5x faster; rerun it on the target machine before
  reporting machine-specific timing.

### 8.4 Spec 3 — GA and shared solver infrastructure

**Goal:** the frozen shared solver API plus a from-scratch Genetic Algorithm
whose evaluation, moves and verification all go through Spec 2.

Implemented under `timetabler/solvers/`:

| File | Responsibility |
| :--- | :--- |
| `common.py` | `ProgressEvent`, `SolveResult`, `StopReason`, `EvalCounter`, `Budget`, `make_streams`, `history_sample`, `SolverContext`, `build_context`, `LightOccupancy`, `vector_clash_counts`, `conflict_event_indices`. |
| `constructive.py` | Seeded randomised-greedy construction (`constructive_solution`, `greedy_solution`) and `initial_population`. |
| `ga_operators.py` | Tournament/roulette selection, elitism, section-block/uniform crossover, five-kind mutation, bounded min-conflicts repair, closed-form diversity. |
| `ga.py` | `DEFAULT_PARAMS`, `resolve_params`, `solve`, `solve_from`, generation loop, stop reasons and result assembly. |

Public API (Spec 4/5/6/7 import these; do not redefine them):

```python
from timetabler.solvers import (
    DEFAULT_PARAMS, resolve_params, solve, solve_from,
    ProgressEvent, SolveResult, StopReason,
    EvalCounter, Budget, make_streams, history_sample,
    SolverContext, build_context, LightOccupancy,
    vector_clash_counts, conflict_event_indices,
    constructive_solution, greedy_solution, initial_population,
    repair, mutate, crossover, diversity,
)

result = solve(problem, {"population": 50, "time_budget_s": 60}, seed=0)
```

**Frozen signature.** `solve(problem, params, seed, callback=None) ->
SolveResult`; `solve_from` keeps it and adds the keyword-only
`initial_population=...`. Do not change these across specs.

**Decisions A1–A3 (also in `docs/decisions.md`):**

- A1 `repair_fraction = 0.5` (profile-driven; `0` disables repair).
- A2 mutation weights `relocate/room/day/swap/lab_swap = 0.40/0.15/0.15/0.20/0.10`.
- A3 `crossover_mix = 0.5` (section-block vs uniform).

**Other Spec 3 decisions:**

- A4 warm start is keyword-only on `solve_from`; warm solutions are used first,
  then padded/truncated.
- A5 `max_evaluations` is the deterministic equal-budget mode; wall-clock runs
  are flagged `deterministic=False`.
- Default `population` is **50** (lowered from PRD's 100 after profiling:
  population 50 reached 42 generations and soft cost 10.97 in 60 s on base,
  while 100 reached 17 generations and cost 12.27; both reached HV 0 at
  generation 1). The raw report is in `docs/decisions.md` §7.
- `repair_fraction` stays **0.5**. The sweep `{0, 0.25, 0.5}` on 3 seeds showed
  repair is required for feasibility (0/3 feasible with repair off) and 0.5
  gave the best mean soft cost (11.075 vs 11.387 for 0.25). A 10-seed, 60 s
  check at population 50 reached HV 0 in **10/10** seeds (mean best cost 11.07,
  mean 43.3 generations, first feasible between generations 1 and 4).
- `build_context` builds vectorised `dom_static`; `vector_clash_counts` is
  cross-checked against `clash_count_for`.
- `conflict_events` was rewritten to use occupancy tables (~41 ms → ~0.75 ms);
  the pairwise scan is retained as `_conflict_events_reference`.
- `apply_move_inplace` updates every cache field incrementally (~1.43 ms →
  ~0.74–0.90 ms); the full-rebuild path is retained as
  `_apply_move_inplace_reference` and both are compared field-by-field.
- Repair never increases HV: the current placement is always a candidate and
  the separable soft bound (~42) is far below `W_H = 1000`; custom H10 rules use
  an explicit `delta_total` check.
- A run stopped by `time_budget_s` is flagged non-deterministic; history's
  `elapsed_s` column is timing metadata and is excluded from the determinism
  comparison (all search-state columns and evaluation counts are identical).

**Static guards.** `tests/test_no_global_random.py` now covers
`timetabler/solvers/` and allows `np.random.SeedSequence`;
`tests/test_no_forbidden_imports.py` includes a test that solvers only import
`timetabler.model`/`timetabler.constraints` through their public `__init__`
exports.

**Handoff.** Spec 4 imports the shared types unchanged and passes its own stream
names through `make_streams(seed, names)`. Spec 5 reuses `LightOccupancy`,
`conflict_event_indices`, `vector_clash_counts`, `repair` and `solve_from`.
Spec 7 writes `result.history` and `result.extra["operator_stats"/"timing"]`
straight into its run records.

### 8.5 Spec 4 — Simulated Annealing implementation snapshot

Implemented under `timetabler/solvers/`:

| File | Responsibility |
| :--- | :--- |
| `sa_schedule.py` | Geometric and budget-driven schedules, segment rebasing on reheating, `T0` calibration by bisection. |
| `sa_moves.py` | Weighted five-kind neighbourhood selection, conflict-biased event choice, locked-event restriction. |
| `sa.py` | SA `DEFAULT_PARAMS`, validation, `solve` / warm-start `solve_from`, Metropolis loop, callbacks, histories and result assembly. |
| `scripts/profile_sa.py` | Manual calibration, throughput/time-split, 60 s evaluation and final-default feasibility report. |
| `tests/test_sa.py` | Schedule/calibration/move tests, budget and stop gates, determinism, locks, result parity and slow base integration. |

Public API additions (GA names remain unchanged):

```python
from timetabler.solvers import sa, solve_sa, solve_sa_from

result = solve_sa(problem, {}, seed=0)
# sa.DEFAULT_PARAMS is authoritative; max_evaluations defaults to 75,000.
```

`solve_sa` has the frozen shared signature
`solve(problem, params, seed, callback=None) -> SolveResult`. `solve_sa_from`
adds keyword-only `initial_solution` and `movable_events`; events outside the
movable set cannot move or act as swap partners. `sample_legal_move` has the
additive optional `allowed` index set, with unchanged unfiltered behavior when
omitted.

**Final profile decisions:** budget-driven cooling is the default and geometric
cooling remains available. Three sequential, single-process 60 s base runs
(seeds 0–2) reached 77,928, 78,060 and 77,738 evaluations; the median rounded
down to the nearest 5,000 sets `max_evaluations = 75,000`. At that final cap,
10/10 seeds were feasible; mean/min/max soft cost was 7.659/7.261/8.175, mean
evaluations 75,000, versus the GA's 11.07 mean soft cost at 60 s. Throughput
was 1,297 iterations/s on the single-process run. Conflict refresh was 0.2% of
measured loop time, so the implementation retains `conflict_events` rather than
switching to the `LightOccupancy` helper. Full decision details and explicit
deviations are in `docs/decisions.md` §10.

Verification after the final default: the full repository suite, including
both slow integration tests, is the final release gate.

### 8.6 Spec 5 — repair, versions and diff implementation snapshot

Implemented under `timetabler/repair/`:

| File | Responsibility |
| :--- | :--- |
| `disruption.py` | `Disruption`, teacher/room constructors, pure `apply_disruption`, `preview_disruption`, `precheck`. |
| `perturbation.py` | `event_delta`, incremental `RepairPenalty` (`PenaltyTerm`), `related_neighbourhood`, `unlock_neighbourhood`. |
| `levels.py` | Level 1 exhaustive reinsertion, Level 2 ejection with `undo_move` rollback, Level 3 restricted SA with the penalty hook. |
| `repair.py` | `repair`, `resolve_repair_params`, `full_resolve`, `RepairResult`, `UnplaceableEvent`, shared finalisation. |
| `scenarios.py` | Seeded `random_disruption` that redraws no-ops. |
| `versions.py` | Immutable `TimetableVersion`, `VersionStore`, independent `diff_solutions`, CSV rows/export. |
| `scripts/profile_repair.py` | Manual 20-scenario repair and reduced-budget repair-vs-full-resolve report. |
| `tests/test_repair.py` | Fast Spec 5 suite plus one `@slow` 20-scenario base test. |

Public API (Spec 6/7 import these; do not redefine them):

```python
from timetabler.repair import (
    DEFAULT_PARAMS, repair, resolve_repair_params, full_resolve,
    RepairResult, UnplaceableEvent,
    Disruption, teacher_unavailable, room_closed,
    apply_disruption, preview_disruption, precheck,
    RepairPenalty, event_delta, related_neighbourhood,
    unlock_neighbourhood, random_disruption,
    VersionStore, TimetableVersion, EventChange,
    diff_solutions, diff_rows, diff_to_csv, DIFF_COLUMNS,
)

result = repair(problem, solution, disruption, params=None, seed=0)
```

**Frozen additions from earlier specs.** `timetabler.constraints.move_effects`
returns the exact `(event_idx, new_placement)` effects of any legal move.
`EmptyDomainError` exposes `.events` and `.explanations`.
`timetabler.data.validate_dataset(dataset)` is the in-memory Pass 3 entry point.
`timetabler.solvers.PenaltyTerm` and
`sa.solve_from(..., penalty=..., initial_solution=..., movable_events=...)`
add the optional penalty hook without changing `penalty=None` behaviour; the
bit-for-bit regression fixture is `tests/fixtures/sa_penalty_none_baseline.json`.

**Decisions C1–C9** are recorded in `docs/decisions.md` §11. In brief: repair
takes `problem` and `seed`; perturbation is measured against the original
placements while directly hit events get provisional legal placements; Level 1
is exhaustive; Level 2 has depth 2/candidate 10/blocker 2 with exact rollback;
Level 3 reuses SA over `A ∪ unlock_neighbourhood`; the report neighbourhood
excludes room type; impossible detection is pre-check then `EmptyDomainError`;
soft-cost deltas use each problem's own normalisers; versions/diff are GUI-free.

**Final assumption (no advisor meeting).** The `δ` scale (room 1, same-day slot
2, day 3, plus `sections - 1` for shared events) with `lambda_perturbation = 20`
is final for the experiment pass and is isolated in
`timetabler/repair/perturbation.py`.

**Measured profile.** On base, 20 seeded repairs (10 teacher/10 room) were
20/20 feasible; median moved events 2.0, median moved fraction 0.118, median
runtime 0.422 s; levels were L1=15, L2=5. Reduced-budget SA full re-solves
(5,000 evaluations, 15 s) reached HV 0 but moved 63–254 events versus 1–6 for
repair. Phase 4's Level-1-only checkpoint was 15/20 HV 0 (teacher 8/10, room
7/10). Full tables are in `docs/decisions.md` §11.3.

**Static guards.** `tests/test_no_global_random.py` now includes
`timetabler/repair/`; `tests/test_no_forbidden_imports.py` checks that repair
imports model/constraints/solvers/data only through their package exports.
**Handoff:** Spec 6 displays `result` fields, `changes`, `diff_to_csv`, the
preview and `VersionStore`; Spec 7 uses `random_disruption`, `full_resolve` and
`stats["levels"]` for E9 and `max_level` ablation.

### 8.7 Spec 6 — Streamlit GUI, registry and fairness snapshot

Implemented under `app/`, `timetabler/constraints/explain.py` and
`timetabler/experiments/`:

| Area | Responsibility |
| :--- | :--- |
| `app/Home.py`, `app/pages/` | Five-page Streamlit flow: Data, Solve, View/Export, Re-schedule, Analytics. |
| `app/services/data_service.py` | Sample/upload loading, whitelist and byte caps, validation summaries and teacher load. |
| `app/services/solve_service.py` | Solver parameter specs, hosted caps, threaded RunController, Stop and sequential comparison. |
| `app/services/view_service.py` | Grid model, filters, escaped-tooltip inputs, CSV/ZIP/PNG/PDF exports and verification badge. |
| `app/services/repair_service.py` | Spec 5 disruption wrappers and result tables. |
| `app/services/analytics_service.py` | Run history, fairness/utilisation tables and Spec 7 empty state. |
| `app/components.py` | Reusable widgets; the only `unsafe_allow_html` site is the escaped grid renderer. |
| `constraints/explain.py` | Hard incidents, exact separable-term contributions and non-numeric context notes. |
| `experiments/registry.py` | Atomic JSON run records, id-based placements and fingerprinted dataset snapshots. |
| `experiments/fairness.py` | Gini, per-teacher attributed cost and grouped summary. |

**Frozen shared APIs:** `PenaltyNote` / `explain_event`; `RunRecord`,
`dataset_fingerprint`, `save_run`, `save_repair_run`, `list_runs`, `load_run`,
`save_dataset_snapshot`; `gini`, `teacher_fairness`, `fairness_summary`.
Spec 7 must import these through `timetabler.experiments` and preserve the
record JSON keys. `problem_dataset(problem)` embeds the current reweighted
config in the dataset snapshot so the fingerprint changes when weights change;
the public one-argument fingerprint API remains stable.

**Decisions U1–U11:** services contain no Streamlit imports; solvers execute in
background threads and Stop is cooperative; hosted budgets are capped; run
registry/fairness are created here; event details use native tooltips plus a
selectable table; explanations use exact values only for separable terms;
repair apply changes the current dataset/problem and version undo restores both;
all uploaded text is HTML-escaped in one renderer; “Run both” is sequential;
demo ZIPs are generated by `scripts/make_demo_assets.py`; optional manual edit
remains deferred.

**Safety and testing:** ZIP uploads are never extracted; only whitelisted
basenames are read, with a running uncompressed-size cap and duplicate-name
rejection. Run records use atomic JSON writes and no pickle. `tests/test_app_*`
guards service import boundaries, escaped HTML, core/app dependency separation,
controller lifecycle, registry round trips, and all-page AppTest smoke behavior.
Run locally with `streamlit run app/Home.py`; `scripts/check_deploy.py` is the
headless health check. Streamlit and plotting dependencies are app dependencies
only; no app dependency is imported by `timetabler/`.

**Handoff:** Spec 7 extends the registry with master `results.csv` ingestion and
experiment outputs; it must reuse `dataset_fingerprint`, `save_run` with
`source="experiment"`, and fairness helpers. The Analytics page reads the
documented results path and degrades to an empty state until those assets exist.

### 8.8 Spec 7 — experiments and report assets snapshot

`timetabler/experiments/` now adds `suites.py`, `datasets.py`, `results.py`,
`manifest.py`, `worker.py`, `runner.py`, `integrity.py`, `__main__.py` and the
`analysis/` package (`stats`, `curves`, `diagnosis`, `tables`, `figures`,
`summary`, `pipeline`). The frozen Spec 6 registry/fairness APIs are reused;
`save_run`/`save_repair_run` gained only additive `run_id`/`extra` keyword
arguments.

**Frozen experiment API:** `run_suite(suite, *, workers, budget_s, eval_budget,
seeds, results_dir, force, allow_dirty, smoke, analyze, retry_failed, dry_run,
resolve_evals, stress_base_s, stress_scale_s, command) -> RunSummary`;
`load_results`, `load_repair_results`, `load_failures`; `RunSpec`; `SEEDS`;
`analyze_results(results_dir, skip_verify=False)`; `verify_results`, `replay`,
`preflight`, `status_summary`, `report_pack`.

**CLI:** `python -m timetabler.experiments {run, analyze, status, preflight,
verify-results, replay, report-pack}`. A real pass is `preflight` then `run
--suite all --workers N`, followed by `verify-results`, `replay --n 3` and
`report-pack`. `--dry-run` prints 282 tasks and the calibrated estimate;
`--smoke` writes 12 tasks/16 records into `results_smoke/`.

**Integrity:** every record is reopened from its fingerprinted dataset snapshot,
independently verified, and its stored hard/soft/total metrics are recomputed;
mismatches make `verify-results` exit non-zero. `replay` re-runs deterministic
evaluation-mode seeds and requires identical placements and history (excluding
wall-clock `elapsed_s`). The smoke test proves tampered placements are detected.
The E9 baseline is the existing E1 SA evals seed-0 run, not a duplicate.

**Statistics and figures:** scipy is confined to `analysis/stats.py`;
matplotlib/plotly are confined to `analysis/figures.py`, and neither is imported
by `timetabler/experiments/__init__.py`. All algorithm colours/linestyles/markers
come from `timetabler/experiments/style.py` (also re-exported by `app.config`).
Table/figures write `.csv`/`.md`/`.tex` and 300 dpi `.png`/`.json` with captions.
X1–X10 are final for the experiment pass (no advisor meeting was held); X8
stress calibration and all measured deviations are in `docs/decisions.md` §13.
The final assumptions are recorded at the top of that file: no reserved blocks
(S9 constant 0), a soft Friday break at slot 27 (S8 weight 20), and the repair
scale 3 > 2 > 1 with `lambda_perturbation = 20`.
