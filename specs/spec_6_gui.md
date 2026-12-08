# Spec 6: Streamlit Web GUI, Run Registry & Deployment

- **Module Paths:** `app/` (Streamlit pages + UI-independent `app/services/`), `timetabler/experiments/registry.py`, `timetabler/experiments/fairness.py`
- **Target Timeline:** Week 2, Days 11–14 (can run in parallel with Spec 7; both only need the finished solvers)
- **Depends on:** Spec 1 (`load_dataset`, `validate_dataset`, exporter, `generate_base_dataset`, `scale_dataset`), Spec 2 (`build_problem`, `problem_stats`, `verify`, `evaluate`, `reweight`, `PROFILES`, `explain_domain`), Spec 3 (`ga`, `ProgressEvent`, `SolveResult`), Spec 4 (`sa`), Spec 5 (`repair`, `preview_disruption`, `VersionStore`, `full_resolve`, `diff_to_csv`)
- **Dependencies (app only):** `streamlit>=1.40`, `plotly`, `pandas>=2.0`, `numpy>=1.24`, `matplotlib` (static PNG/PDF export), `pytest`. None of these is on the forbidden list; the solver core still needs none of the app dependencies.
- **Consumed by:** the demo video, the live web link, Spec 7 (shares the registry and fairness modules)

---

## 1. Objective & Scope

A five-page Streamlit app (**1 Data -> 2 Solve -> 3 View & Export -> 4 Re-schedule -> 5 Analytics**) that exposes everything the engine does, with these guarantees (PRD §5, G1–G6):

1. **Only public interfaces.** Pages call `timetabler.*` package exports. The GUI contains **no constraint, cost or move logic**; every number on screen comes from `evaluate`, `verify`, `repair` or `explain_event`.
2. **Testable without a browser.** All non-trivial logic lives in `app/services/` (no `import streamlit` there). Pages are thin and are smoke-tested with Streamlit's `AppTest`.
3. **Honest validity.** The "Verified: 0 hard violations" badge appears **only** after `verify()` passes on the exact timetable being shown.
4. **Stop works.** The solver runs in a background thread; the Stop button returns the best solution found so far.
5. **Every run is recorded** (`runs/` JSON + history CSV), reproducible and re-openable.
6. **Deployable** to Streamlit Community Cloud (the "demo web link") with capped compute in hosted mode.

**Non-goals:** the experiment batch runner, statistics and report figures (Spec 7; the Analytics page only displays what it produces), user accounts or multi-user collaboration, a database (files only), drag-and-drop editing (Streamlit cannot do it; see the optional P2 selectbox editor in §11).

---

## 2. File Structure

```text
app/
├── Home.py                      # entry point: `streamlit run app/Home.py`; stepper, status panel, prerequisites
├── config.py                    # is_hosted(), caps, paths (runs/, data/), UI constants, colour palette
├── state.py                     # typed AppState in st.session_state["app"]: accessors, reset helpers
├── components.py                # reusable widgets: validation table, cost bars, grid renderer, banners
├── pages/
│   ├── 1_Data.py                # UI-D1..D6
│   ├── 2_Solve.py               # UI-S1..S6
│   ├── 3_View_and_Export.py     # UI-V1..V6 (+ optional V7)
│   ├── 4_Re-schedule.py         # PRD §5.4 steps 1-11
│   └── 5_Analytics.py           # run history, fairness, utilisation, experiment figures
└── services/                    # NO streamlit imports; pure, unit-tested
    ├── data_service.py          # upload handling, sample datasets, summary card, teacher-load table, report CSV
    ├── solve_service.py         # PARAM_SPECS, RunController, RunManager, comparison runs, history -> DataFrame
    ├── view_service.py          # GridModel, filters, tooltips, event details, CSV/ZIP/PNG/PDF exports, verification badge
    ├── repair_service.py        # form -> Disruption, run/apply/undo/redo via VersionStore, diff tables
    └── analytics_service.py     # run-history tables, comparison figures, utilisation tables, results.csv loader

timetabler/experiments/          # small shared modules created HERE because the GUI needs them first
├── __init__.py                  # (Spec 7 extends)
├── registry.py                  # RunRecord, save_run(), load_run(), list_runs(), dataset_fingerprint()
└── fairness.py                  # teacher_fairness(), gini(), fairness_summary()

timetabler/constraints/
└── explain.py                   # explain_event() (Spec 2 addition, see §3)

.streamlit/config.toml           # theme, upload size, usage stats off
scripts/make_demo_assets.py      # builds data/demo_defects.zip (5 injected defects) and data/demo_fixed.zip
tests/
├── test_app_services.py         # data / solve / view / repair / analytics services
├── test_registry.py             # registry + fairness
├── test_explain_event.py        # explain_event
├── test_app_static.py           # import-boundary, HTML-escape and unsafe_allow_html guards
├── test_app_pages.py            # AppTest smoke tests for all five pages
└── test_app_boot.py             # @slow: real `streamlit run` health check
```

---

## 3. Required Additions to Earlier Specs & New Shared Modules

1. **Spec 2, `explain_event(problem, solution, event_idx) -> list[PenaltyNote]`** in `constraints/explain.py`, exported from `timetabler.constraints` (needed for UI-V3 "which soft penalties does this event contribute to").

```python
@dataclass(frozen=True)
class PenaltyNote:
    term: str                    # "H1","H2","H4","S1".."S11"
    kind: Literal["hard", "exact", "context"]
    amount: float | None         # weighted contribution for "exact"; incident count for "hard"; None for "context"
    message: str                 # human sentence, e.g. "Section BSCS-5A has a 2-period gap before this class on Tue"
    related_events: tuple[str, ...] = ()
```

   - **Hard:** one note per H1/H2/H4 clash this event takes part in, with the clashing event ids.
   - **Exact:** for the separable terms S3, S7, S8, S9, S11 the weighted contribution of **this event** (`w * separable_soft_raw / soft_norms`); the sum over all events equals `evaluate(...).soft_weighted[Si]` (tested).
   - **Context (decision U6):** for S1, S2, S4, S5, S6, S10 no numeric blame is invented (these terms belong to a section-day, teacher-day or offering, not to one event). The note states the situation this event is part of: adjacent idle gap, membership in a run longer than 3, a same-day sibling session of the same offering, a building change right before or after, the teacher's load that day versus their mean, a violated student demand.
2. **New `timetabler/experiments/registry.py` and `fairness.py`** (specified in §8 and §10). Spec 7 extends them (master `results.csv`, ingestion of GUI runs) but must not change their existing signatures or the run-record JSON keys.
3. **Spec 1 robustness checks** (verify with tests; fix in Spec 1 if they fail): a ZIP with path-traversal member names (`../x.csv`, absolute paths) never reads or writes outside its working directory; a malformed or empty CSV yields `ERROR` issues, **not** an exception. The GUI wraps `load_dataset` in `try/except` as a last resort, but the loader must be the first line of defence.
4. **Dependency pins** in `requirements.txt`: `streamlit>=1.40` (needs `st.fragment(run_every=...)` and `st.dataframe(on_select=...)`), `plotly`, `matplotlib`.
5. **Demo assets** (decision U10): `scripts/make_demo_assets.py` writes `data/demo_defects.zip` (the base bundle with the five Spec 1 test defects injected: duplicate ID, orphan teacher FK, negative credit hours, teacher slot overload, lab course with no lab rooms) and `data/demo_fixed.zip` (the clean base bundle). These make the video segment "upload -> show validation errors -> fix -> clean report" reproducible.

---

## 4. Session State & Navigation (`app/state.py`, `app/Home.py`)

One typed object under `st.session_state["app"]` (never scattered keys):

```python
@dataclass
class AppState:
    dataset: Dataset | None; dataset_id: str | None; dataset_fingerprint: str | None
    report: ValidationReport | None; override_errors: bool
    base_problem: Problem | None            # built from the dataset with the dataset's own weights
    weights_profile: str                    # "balanced" | "student_centric" | "faculty_centric" | "custom"
    weights: dict[str, float]
    problem: Problem | None                 # base_problem reweighted; the one every solver run uses
    solution: Solution | None; solution_label: str | None; solution_run_id: str | None
    verification: VerificationReport | None # for the CURRENT solution, recomputed whenever solution changes
    versions: VersionStore | None           # Spec 5; v0 = the timetable adopted as current
    controller: RunController | None; comparison: list[RunController]
    last_repair: RepairResult | None
    hosted: bool
```

Rules:
- Every page starts with `require(state, needs=...)`: if a prerequisite is missing it renders a short guidance message with a link to the right page and `st.stop()`s. A page **never raises** because the user skipped a step.
- Replacing the dataset resets everything downstream (problem, solution, verification, versions, controller, comparison, repair).
- Whenever `solution` changes, `verification = verify(problem, solution)` is recomputed immediately (38 ms), so no page can show a stale badge.
- `Home.py` shows the stepper (five steps with a status mark each: done / pending / blocked), the current dataset and weights profile, the current timetable's label and verification state, and the run count.

---

## 5. Page 1: Data (`1_Data.py`, `data_service.py`) — UI-D1…D6

### 5.1 Service API

```python
SAMPLE_DATASETS = {"base": ..., "scaled_50": ..., "scaled_150": ...}   # ids shown in the UI

def load_sample(sample_id: str) -> LoadOutcome
def load_uploads(files: dict[str, bytes], *, max_total_bytes: int) -> LoadOutcome
def load_zip(data: bytes, *, max_uncompressed_bytes: int) -> LoadOutcome

@dataclass(frozen=True)
class LoadOutcome:
    dataset: Dataset | None; report: ValidationReport | None
    ignored_files: list[str]            # unknown names that were not used
    error: str | None                   # friendly message when the bundle could not be read at all
```

- **UI-D1:** upload several files or one ZIP; a **Load sample dataset** control loads `base`, `scaled_50` or `scaled_150` (prefer `load_dataset("data/<id>")` so the loader path is exercised; fall back to the deterministic generator if the folder is missing in a hosted checkout).
- **File safety:** only whitelisted base names are written to a fresh temp directory (`courses.csv`, `sections.csv`, `teachers.csv`, `teacher_availability.csv`, `rooms.csv`, `offerings.csv`, `student_demands.csv`, `config.json`); other names are ignored and listed in `ignored_files`; total upload cap `max_total_bytes` (default 20 MB; same value in `.streamlit/config.toml`); ZIPs are additionally capped on **uncompressed** size (default 100 MB) before any extraction; the temp directory is always removed.
- **UI-D2 summary card** (`summary_card(dataset, report, problem | None)`): counts for courses, sections, teachers, rooms (lecture and lab), offerings, **events** (needs a `Problem`), total demanded vs available slots and utilisation (from `report.stats`), and the **search-space estimate** `~10^N` from `problem_stats`. If `build_problem` raises `EmptyDomainError`, the card shows the explanation table (`explain_domain` rows) instead of crashing.
- **UI-D3 validation table:** `issues_dataframe(report)` with columns `level, code, file, row, field, entity_id, message, suggested_fix`; level multiselect filter and a text search; selecting a row opens a detail panel (file, row, field, message, suggested fix); `report_to_csv(report) -> str` for the download.
- **UI-D4 gating:** the Solve page is disabled while `report.error_count > 0`. An explicitly labelled override ("Solve despite validation errors - for experiments only") is offered **only if** a `Dataset` object exists and a `Problem` can be built; otherwise Solve stays disabled with the reason ("no valid dataset could be built").
- **UI-D5 teacher load chart:** `teacher_load_table(dataset) -> DataFrame` with `teacher_id, name, rank, employment, demanded, available, ratio, max_weekly`; a bar chart of demanded vs available per teacher, highlighting `demanded > available` (the same teachers `validate_dataset` flags with `E_TEACHER_OVERLOAD`; tested for equality on a crafted dataset).
- **UI-D6 weights panel:** a profile selector (Balanced / Student-centric / Faculty-centric from Spec 2 `PROFILES`) or per-term numeric inputs for `S1..S11` (non-negative; `hard_weight` is displayed, not editable). The result is `problem = reweight(base_problem, weights)` and `weights_profile` (`"custom"` when edited). The weights are stored with every run.

---

## 6. Page 2: Solve (`2_Solve.py`, `solve_service.py`) — UI-S1…S6

### 6.1 Parameter forms generated from the solver defaults

```python
@dataclass(frozen=True)
class ParamSpec:
    key: str; label: str; kind: Literal["int", "float", "choice", "bool", "optional_float", "dict"]
    min: float | None; max: float | None; step: float | None; choices: tuple | None
    help: str; advanced: bool

PARAM_SPECS: dict[str, list[ParamSpec]]     # {"ga": [...], "sa": [...]}
def default_params(algorithm) -> dict       # == ga.DEFAULT_PARAMS / sa.DEFAULT_PARAMS (copied, never re-typed)
def build_params(algorithm, form_values: dict, hosted: bool) -> dict   # validated through the solver's resolve_params
```

- Defaults are **read from `DEFAULT_PARAMS`**, never retyped, so the GUI cannot drift from the solvers. A test asserts every key of each `DEFAULT_PARAMS` has a `ParamSpec` (or is explicitly listed as hidden) and that default form values round-trip through `resolve_params` unchanged.
- **UI-S2 controls:** GA = population, generations, `p_c`, `p_m`, elite %, tournament `k`, repair steps (plus advanced: selection, crossover mix, repair fraction, adaptive mutation); SA = `T_0` (auto or manual), cooling type, `alpha` (geometric only), `T_min` ratio, moves per temperature, move mix, conflict bias, reheating (max reheats); common = **seed** (default 0), **budget mode** ("Equal wall-clock: time budget (s)" or "Equal evaluations: max evaluations") and the budget value. Out-of-range input is clamped or rejected with a message from the solver's own validation, never a traceback.
- **Hosted mode** (`config.is_hosted()`, env `TIMETABLER_HOSTED=1`): time budget capped (default 60 s), evaluation cap lowered, one run at a time process-wide, `scaled_150` allowed with a warning about speed. The default budget mode in hosted runs is wall-clock (decision U3). SA's budget schedule is then time-driven, so results are flagged non-deterministic; the result card says so.

### 6.2 `RunController` (background execution, UI-S3/S4)

```python
class RunStatus(str, Enum): IDLE; RUNNING; STOPPING; FINISHED; FAILED

@dataclass(frozen=True)
class RunRequest:
    algorithm: Literal["ga", "sa"]; params: dict; seed: int; weights_profile: str; label: str

class RunController:
    def __init__(self, problem: Problem, request: RunRequest, *, sync: bool = False): ...
    def start(self) -> None            # thread by default; sync=True runs inline (tests, AppTest)
    def stop(self) -> None             # sets the stop flag; the solver callback returns False at its next event
    status: RunStatus
    def events(self) -> list[ProgressEvent]    # snapshot copy, thinned to <= 5000
    def latest(self) -> ProgressEvent | None
    result: SolveResult | None; error: str | None
    elapsed_s: float

class RunManager:                       # process-wide singleton (st.cache_resource in the app)
    max_concurrent: int = 1
    def try_acquire(self, owner: str) -> bool; def release(self, owner: str) -> None
```

Rules (these are the lessons from Streamlit's execution model):
- **The worker thread never touches `st.session_state` or any `st.*` call.** It appends `ProgressEvent`s to the controller's lock-protected buffer; the page reads them.
- **Why not a callback in the script thread** (PRD's wording): a Stop button click triggers a script rerun, which would kill an inline solver call, so Stop could never return a result. A background thread plus polling avoids that (decision U2).
- **Polling:** the progress section is an `st.fragment(run_every=0.5)` that redraws from `controller.events()` while `status in {RUNNING, STOPPING}` and stops polling afterwards.
- **Callback contract:** the controller's callback returns `False` once `stop()` has been called (the only value that stops a solver), else `True`. Stop latency is one callback interval (GA: one generation, about 1 s; SA: 500 iterations, about 0.4 s); the UI shows "Stopping...".
- **Failures are captured**, not propagated: any exception (including the solver's evaluate/verify `AssertionError`) becomes `status=FAILED` with a readable message; the page shows it and stays usable.
- A second `start()` while another run holds the manager is refused with a clear message.
- The event buffer is bounded (thinned by dropping every second old event beyond 5000).

### 6.3 Page behaviour

- **UI-S1:** algorithm selector `GA`, `SA`, or `Run both and compare`. "Both" runs the two algorithms **sequentially** with the same problem, weights and budget mode (decision U9); the page shows the fairness note ("same dataset, weights, evaluator and budget; evaluation counts differ in cost - see timing").
- **UI-S4 live view:** convergence chart (Plotly): best-so-far cost, plus GA population mean or SA current cost, x = generation/iteration with a toggle for evaluations or seconds, optional log-y, a vertical marker at the first feasible point. Live counters (`st.metric`): hard violations, soft penalty (`best_soft`), elapsed, evaluations, and temperature + acceptance rate (SA) or diversity + feasible count (GA).
- **UI-S5 result card:** final HV with `hard_by_type`, soft total, a bar chart of `soft_weighted` per term S1..S11, runtime, seed, stop reason ("Stopped by user" for `callback_stop`), evaluations (full + delta), time to first feasible, and a `deterministic` note; a **warning banner if HV > 0** listing the top conflicting events from `verification.violations`. For "both", the two cards sit side by side with a small comparison table.
- **UI-S6:** every finished run (including stopped ones) is saved through `registry.save_run(...)` and appears in the run-history table (id, time, algorithm, dataset, seed, HV, soft, runtime, stop reason, source); a past run can be **re-opened as the current timetable** (only if its dataset fingerprint matches the loaded dataset, otherwise the button explains why and offers to load the stored dataset snapshot).
- **Adopting a result:** an explicit "Use this timetable" button sets `solution`, `verification`, and a fresh `VersionStore` (v0). The first successful run on a dataset is adopted automatically; later runs are not (so existing repair versions are never silently discarded; the page warns if versions beyond v0 exist).

---

## 7. Page 3: View & Export (`3_View_and_Export.py`, `view_service.py`) — UI-V1…V6

### 7.1 Grid model (pure; the page only renders it)

```python
@dataclass(frozen=True)
class CellEntry:
    event_id: str; course_id: str; title: str; teacher: str; room: str; sections: tuple[str, ...]
    kind: Literal["lecture", "lab"]; span: int          # periods occupied (3 for a lab block)
    is_continuation: bool                               # True for the 2nd/3rd period of a lab block
    clash: bool; tooltip: str

@dataclass(frozen=True)
class GridModel:
    view: Literal["section", "teacher", "room"]; entity_id: str
    days: tuple[str, ...]; period_labels: tuple[str, ...]
    cells: dict[tuple[int, int], list[CellEntry]]       # (day_idx, period_idx) -> entries
    shaded: dict[tuple[int, int], str]                  # "friday_break" | "reserved" | "blocked" | "closed"
    dimmed_events: frozenset[str]                       # filtered out but kept for context (optional)

def build_grid(problem, solution, view, entity_id, filters=None, verification=None) -> GridModel
def entity_choices(problem, view) -> list[tuple[str, str]]     # (id, display label)
```

- **UI-V1:** three views (Section, Teacher, Room) with an entity dropdown; columns = days, rows = periods.
- **UI-V2:** each cell shows course code and title, teacher, room; **lecture vs lab is conveyed by colour and by a text label** ("LAB"); a 3-slot lab block is drawn as one merged cell (`rowspan`); shared electives appear in both sections' grids. Shaded cells: Friday break and reserved blocks in every view, teacher `blocked` slots in the teacher view, room `closed_slots` in the room view, each with a legend entry.
- **Clashes:** if two events fall in the same cell, both are shown stacked with a warning mark and the cell flagged (hard violations are visible, never hidden).
- **UI-V4 filters** (`GridFilters`): day, course type, teacher rank, employment, building. Non-matching events are hidden (or dimmed when "show context" is ticked).
- **UI-V3:** each cell has a **native browser tooltip** (the HTML `title` attribute) with course, teacher, room, sections, duration and the event's penalty notes from `explain_event`; clicking an event in the list below the grid (`st.dataframe(on_select=...)`) opens a full detail panel with every note, split into hard / exact / context (decision U5; Streamlit cannot receive clicks from raw HTML).

### 7.2 Safe HTML rendering (decision U8)

- The grid is rendered by **one function**, `components.render_grid_html(grid) -> str`, using `st.markdown(..., unsafe_allow_html=True)`. **It is the only place `unsafe_allow_html` may appear** (enforced by a test).
- **Every** dynamic string (course titles, teacher names, room ids, sections, tooltips) passes through `html.escape` before insertion. User-uploaded CSVs are untrusted: a title like `<script>alert(1)</script>` must render as text (tested).
- No colour-only encoding: lecture/lab/clash/shaded each also carry a text or symbol label; the palette is colour-blind-safe and passes a contrast check in `config.py` (documented).

### 7.3 Exports (UI-V5)

```python
def export_full_csv(problem, solution) -> str                       # one row per event
def export_zip_by_entity(problem, solution, by: Literal["section", "teacher"]) -> bytes
def render_grid_png(grid) -> bytes                                   # matplotlib, Agg backend
def render_grid_pdf(grid) -> bytes
```

- **Full CSV columns (fixed order):** `event_id, offering_id, course_id, course_title, sections, teacher_id, teacher_name, room_id, day, start_period, start_label, duration, course_type`. Rows sorted by `event_id`; `sections` joined with `;`; encoding `utf-8-sig` (opens correctly in Excel).
- **Per-section ZIP:** one CSV per section (a shared elective appears in each attached section's file); **per-teacher ZIP:** one CSV per teacher. Both use the same columns; file names are the sanitised entity ids.
- **PNG/PDF** of the currently selected grid, from the same `GridModel` (no second renderer logic); both return valid bytes (PNG signature, `%PDF` header).

### 7.4 Validity badge (UI-V6)

`verification_badge(verification) -> Badge` returns `verified=True` **only** when `verification.is_feasible`; the page shows "Verified: 0 hard violations" in that case. Otherwise it shows "Not feasible: N hard violations" and a table (`constraint_id`, event ids, day/period label of `slot`, detail). The verification is always the one computed in `state` for the current solution, so a timetable loaded from disk is never badged before it has been verified.

---

## 8. Page 4: Re-schedule (`4_Re-schedule.py`, `repair_service.py`) — PRD §5.4

### 8.1 Service API (wraps Spec 5; no repair logic here)

```python
def build_disruption(problem, kind, entity_id, scope, days, periods) -> Disruption   # raises ValueError -> shown inline
def preview(problem, solution, disruption) -> DisruptionPreview
def run_repair(problem, solution, disruption, params, seed) -> RepairResult
def result_tables(result) -> ResultTables       # changes (diff rows), unplaceable (with filter explanations), metrics
```

### 8.2 Page flow (maps to PRD steps 1–11)

1. **Declare:** type (teacher unavailable / room closed), entity dropdown, scope (whole week, selected days, days + periods); live preview "N events directly hit" (`preview_disruption`, with a by-section list).
2. **Snapshot:** v0 exists from the adopted timetable (`VersionStore`); the page shows the version list.
3. **Run repair** with a small advanced panel (`lambda_perturbation`, `max_level`, seed). Runs in the background controller (`sync=True` in tests); a spinner shows elapsed time; **repair time is typically under 1 s**, but the page also works for a Level 3 run.
4. **Result banner by status:** `repaired` (green, level reached), `no_op`, `partial` (warning), `impossible` (error with the explanation: the pre-check issues or the empty-domain filter table). **Never a traceback.**
5. **Metrics:** moved events, moved fraction, perturbation, soft cost before/after and delta, runtime, evaluations, level, warnings (including the Level 3 warning). A caption states the `delta_soft` normaliser caveat (decision C8).
6. **Diff view:** side-by-side before/after grids for a chosen entity (section, teacher or room) with changed cells highlighted, plus the changed-events table (event, old cell, new cell, kind, δ, level, reason). **Export diff CSV** via `diff_to_csv`.
7. **Partial results:** unplaceable events with reasons and per-filter counts, and a **"Run full re-solve from current timetable"** button (`full_resolve(warm_start=True)`, with a hosted-mode time cap).
8. **Apply / Undo / Redo:** *Apply* calls `VersionStore.apply(result)` (only `repaired` or `no_op`), making `vN+1` the current timetable; **the current `Dataset` and `Problem` are replaced by the disrupted ones** (decision U7), so later solves and views respect the disruption; the page says so explicitly. *Undo/Redo* restore bit-identical earlier versions, including their problem. The version list shows labels and parents.

---

## 9. Page 5: Analytics (`5_Analytics.py`, `analytics_service.py`)

Four tabs; **each degrades gracefully** (a clear empty-state message, never an exception) when its inputs are missing.

1. **Run history:** table from `registry.list_runs()` with filters (algorithm, dataset, source); select two or more runs to overlay convergence curves, compare per-term soft breakdowns as stacked bars, and export the comparison table as CSV.
2. **Fairness (current timetable):** per-teacher attributed soft penalty (`CostBreakdown.per_teacher`, labelled as "teacher-attributed: S2 teacher runs, S3, S6") grouped by rank and employment, with **Gini coefficient** and **max/mean ratio** (`fairness_summary`); bar chart of teachers sorted by penalty. Supports the Task 5 ethics discussion.
3. **Utilisation:** room utilisation by room and building (occupied slots / available slots), teacher load (demanded vs `max_weekly`), per-section idle gaps. Computed from the solution's placements and `Dataset` (pure counting; any value that is also a soft-cost term must match `evaluate`, tested for S1 gaps).
4. **Experiments:** if `results/results.csv` and the figure files from Spec 7 exist, show the standard figures (E1–E9) with their captions and a CSV download for each table; otherwise show how to produce them (`python -m timetabler.experiments run --suite all`). The page never imports Spec 7 internals beyond what that spec exports; until Spec 7 exists the tab shows the empty state.

---

## 10. Run Registry & Fairness (`timetabler/experiments/`)

### 10.1 Run record (JSON per run, authoritative schema; PRD §6.1)

`runs/<run_id>.json` and `runs/<run_id>.history.csv` (the solver's `history`, at most 2,000 rows, columns exactly as in Spec 3 §4.5 / Spec 4 §9):

```python
@dataclass(frozen=True)
class RunRecord:
    run_id: str                       # "<UTC timestamp>-<algo>-s<seed>-<6-hex-hash>", unique, sortable
    created_at: str                   # ISO-8601 UTC
    source: Literal["gui", "experiment", "repair"]
    algorithm: str                    # "ga" | "sa" | "repair" | "full_resolve_warm" | "full_resolve_cold"
    dataset_id: str                   # "base", "scaled_50", "scaled_150" or "upload"
    dataset_scale: float | None
    dataset_fingerprint: str          # sha256 of the canonical dataset JSON (config + weights included)
    seed: int
    params: dict                      # fully RESOLVED params
    weights_profile: str; weights: dict[str, float]; hard_weight: float
    environment: dict                 # python, numpy, pandas, streamlit versions, git commit if available
    metrics: dict                     # hard_violations, hard_by_type, soft_total, soft_raw, soft_normalized,
                                      # soft_weighted, total, runtime_s, evaluations, full_evaluations,
                                      # delta_evaluations, stop_reason, feasible, time_to_first_feasible_s,
                                      # evals_to_first_feasible, deterministic
    placements: list[list]            # [[event_id, start_slot, room_id], ...] (ids, never indices)
    history_file: str | None
    verification: dict                # {"is_feasible": bool, "hard_violations": int}
    extra: dict                       # solver extra (operator_stats / move_stats / timing), JSON-safe
```

```python
def dataset_fingerprint(dataset: Dataset) -> str
def save_run(problem: Problem, result: SolveResult, *, source: str, dataset_id: str,
             weights_profile: str, runs_dir: Path | None = None) -> RunRecord
def list_runs(runs_dir: Path | None = None) -> list[RunRecord]           # newest first; corrupt files skipped with a warning
def load_run(run_id: str, problem: Problem, runs_dir: Path | None = None) -> tuple[RunRecord, Solution]
def save_dataset_snapshot(dataset: Dataset, runs_dir: Path | None = None) -> Path   # runs/datasets/<fingerprint>/ via the Spec 1 exporter
```

Rules: **JSON only, no pickle**; `placements` hold ids, and `load_run` validates every event id and room id against the given problem and **refuses** (clear `ValueError`) if the fingerprint differs; writes are atomic (temp file then rename); `run_id` collisions are impossible by construction; weights and profile are always stored (UI-D6); uploaded datasets are snapshotted so their runs stay re-openable.

### 10.2 Fairness (shared with Spec 7)

```python
def gini(values: Sequence[float]) -> float                               # 0 for all-equal, (n-1)/n when one holds everything
def teacher_fairness(problem: Problem, solution: Solution, breakdown: CostBreakdown | None = None) -> pd.DataFrame
    # columns: teacher_id, name, rank, employment, penalty (breakdown.per_teacher[t]), load_slots
def fairness_summary(df: pd.DataFrame) -> dict
    # overall and per group (rank, employment): mean, median, max, max_mean_ratio, gini, n
```

`per_teacher` is the Spec 2 attribution (weighted S2 teacher runs + S3 + S6, plus hard-violation weight for clashes); the GUI labels it exactly that way.

---

## 11. Optional P2: Manual Edit (only after every P0 acceptance criterion passes)

A selectbox editor on the View page (decision U11): choose an event, choose a target day, period and room from the **legal domain** (`problem.domains`), see the exact `delta_total` result (`d_hv`, `d_total`) **before** applying, and the verifier's violation list after. Apply creates a new version through `VersionStore`. Drag-and-drop (PRD UI-V7 wording) is not feasible in Streamlit; the selectbox preview satisfies "real-time cost delta" and the verifier output satisfies "highlighting". Skip entirely if time is short; nothing else depends on it.

---

## 12. Deployment (the "demo web link")

- **Target:** Streamlit Community Cloud, main file `app/Home.py`, Python 3.11, dependencies from `requirements.txt`, sample data committed under `data/` (small CSVs only).
- **`.streamlit/config.toml`:** `server.maxUploadSize = 20`, `browser.gatherUsageStats = false`, a theme matching `config.py`'s palette.
- **Hosted mode** (`TIMETABLER_HOSTED=1` in the app's secrets/environment): caps in §6.1; `runs/` is ephemeral on the host (stated in the README and on the page: "download your run records if you need them").
- **Resource limits:** the free tier has about 1 GB RAM and shared CPU, so expect solver runs about 2x slower than locally; defaults and the caps account for this; the Solve page shows the achieved evaluations per second after each run so slow hosts are visible, not mysterious.
- **Health:** `scripts/check_deploy.py` starts the app headlessly, waits for `/_stcore/health`, and exits non-zero on failure (also used by `test_app_boot.py`).
- **Reproducibility:** the README documents local run (`streamlit run app/Home.py`), hosted deployment steps and the demo assets.

---

## 13. Design Rationale (for the report and the viva)

| Decision | Why |
| :--- | :--- |
| Services without Streamlit imports | Everything that can be wrong is unit-testable in milliseconds; pages are thin enough to smoke-test; a FastAPI wrapper stays possible (PRD §3) |
| Background thread + fragment polling, not an inline callback | A Stop click reruns the script and would kill an inline solver; a thread with a stop flag lets Stop return the best-so-far result |
| Worker never touches `st.*` | Streamlit session state and widgets are bound to the script thread; touching them from a worker is a classic source of silent corruption |
| Verified badge tied to `verify()` on the shown timetable | The product's central claim is "valid timetable"; it must never rest on incremental state or a stale object |
| Exact notes vs context notes in `explain_event` | Only separable terms can be attributed to one event without inventing numbers; the rest is described honestly as context |
| HTML escape + single `unsafe_allow_html` site | Uploaded CSV text is untrusted and reaches raw HTML; one audited function removes the XSS risk |
| Native tooltips + selectable list | Streamlit cannot capture clicks in raw HTML; this gives hover and click detail without a custom component |
| Registry stores ids and a dataset fingerprint | Re-opening a run on a different dataset would silently mis-render; the fingerprint turns that into a clear refusal |
| Defaults read from `DEFAULT_PARAMS` | The GUI can never disagree with the solvers about what "default" means |

---

## 14. Tests

Service tests run in the fast suite; page smoke tests use `streamlit.testing.v1.AppTest` with `sync=True` controllers and tiny budgets; the boot test is `@pytest.mark.slow`.

### 14.1 Services (`tests/test_app_services.py`)

1. **Uploads:** only whitelisted files are used; unknown names appear in `ignored_files`; oversize bundles and zip bombs (uncompressed cap) are refused with `error` set; a ZIP with path-traversal names writes nothing outside the temp directory (checked by listing the parent directory before and after); garbage bytes, an empty CSV and a CSV with missing columns return a `LoadOutcome` (an `error` or `ERROR` issues), **never an exception**; the temp directory is removed in every case.
2. **Samples and summary:** the three samples load with `error_count == 0`; summary counts equal the dataset's and `problem_stats`' (255 events on base); the search-space estimate is present; an empty-domain dataset shows the explanation rows instead of crashing.
3. **Validation table:** columns exact; level filter and search work; `report_to_csv` round-trips through `csv`; the override is offered only when a Dataset object exists.
4. **Teacher load:** `teacher_load_table` rows with `demanded > available` equal the teachers flagged `E_TEACHER_OVERLOAD` by `validate_dataset` on a crafted dataset.
5. **Params:** every key of `ga.DEFAULT_PARAMS` and `sa.DEFAULT_PARAMS` has a `ParamSpec` or a hidden marker; default form values round-trip through `resolve_params` unchanged; out-of-range values are rejected with the solver's message; hosted mode clamps time and evaluation budgets.
6. **`RunController`:** lifecycle `IDLE -> RUNNING -> FINISHED`; the final placements for a given `(seed, params)` with an evaluation budget equal a direct `solve(...)` call (determinism through the controller); `stop()` mid-run yields `stop_reason == "callback_stop"`, a verified best-so-far result and `status == FINISHED`; a solver exception (monkeypatched) yields `status == FAILED` with a message and no exception escaping; the buffer never exceeds its bound; `RunManager` refuses a second concurrent start; no `streamlit` import exists in `app/services/` (also in the static test).
7. **Comparison run:** "both" executes GA then SA sequentially with the same problem, weights and budget mode and returns two labelled results.
8. **Weights:** profile selection produces exactly the Spec 2 `PROFILES` weights; a custom edit sets `weights_profile == "custom"`; negative weights are rejected; the problem solved uses the edited weights (`result.params`/`record.weights` equal them).
9. **Grid model (hand-built fixture):** section, teacher and room views place events in the right `(day, period)`; a lab block has `span == 3` with two continuation cells; a clash puts two entries in one cell and sets `clash`; shaded cells match Friday break, reserved, teacher blocked and room closed; shared electives appear in both sections' grids; filters (day, type, rank, employment, building) hide or dim exactly the expected events.
10. **HTML safety:** `render_grid_html` escapes `<script>`, quotes and `&` in titles, names and tooltips; the output contains no raw `<script`.
11. **Exports:** the full CSV has the fixed columns, `utf-8-sig` encoding and 255 rows on base, sorted by `event_id`; the per-section ZIP has 16 files and its row total equals the sum over events of their section counts; the per-teacher ZIP has one file per teacher with rows summing to 255; PNG bytes start with the PNG signature and PDF bytes with `%PDF`.
12. **Verification badge:** a feasible solution gives `verified=True`; an infeasible one lists violations with day/period labels; a solution without a computed verification is never badged.
13. **Repair service:** `build_disruption` rejects bad input with readable `ValueError`s; `preview` equals Spec 5's; run + apply + undo + redo through `VersionStore` restore the exact solution **and** problem (bit-identical placements, same `Dataset` weights); an `impossible` result renders explanation rows without raising; `result_tables` columns are exact.
14. **Analytics:** run-history tables handle zero, one and many runs; overlay figures build for two runs of different algorithms; utilisation S1 gaps equal `evaluate(...).soft_raw["S1"]`; the `results.csv` loader returns an empty state when the file is missing.

### 14.2 Registry, fairness, explain (`tests/test_registry.py`, `tests/test_explain_event.py`)

15. **Registry:** `save_run` -> `load_run` returns bit-identical placements; the JSON contains every key of §10.1; the history CSV has at most 2,000 rows with the solver's columns; `dataset_fingerprint` is stable across processes and changes when a weight or a datum changes; `load_run` refuses a mismatched fingerprint and unknown event or room ids; corrupt JSON is skipped by `list_runs` with a warning; writes are atomic (no partial file when interrupted, simulated); an uploaded dataset's snapshot reloads to an equal fingerprint.
16. **Fairness:** `gini([1,1,1,1]) == 0`; `gini([0,0,0,1]) == 0.75`; `max_mean_ratio` hand-checked; grouped sums equal the totals; empty groups are handled.
17. **`explain_event`:** on a hand-built fixture, each separable term's exact amount equals the hand-computed value and the sum over all events equals `evaluate(...).soft_weighted` for `S3, S7, S8, S9, S11` on 100 random solutions; hard notes name the clashing events for H1, H2 and H4; context notes appear for the right situations (gap, 4-run, same-day sibling, building change, violated demand) and carry `amount=None`.

### 14.3 Static guards and pages (`tests/test_app_static.py`, `tests/test_app_pages.py`, `tests/test_app_boot.py`)

18. **Import boundary (AST):** nothing under `app/services/` imports `streamlit`; `app/` imports `timetabler` only through package-level exports (no `timetabler.<pkg>.<module>`); no forbidden solver libraries; no `pickle`, `eval`, `exec`.
19. **`unsafe_allow_html`** appears exactly once in `app/`, inside `components.render_grid_html`.
20. **Page smoke tests (`AppTest`):** each page runs without exception in the empty state and shows its guidance message; after loading the sample dataset the Data page shows the summary card and an empty validation table; the Solve page with `sync=True` and a tiny budget produces a result card and a saved run; the View page renders a non-empty grid for each of the three views and the "Verified" badge; the Re-schedule page applies a repair and undoes it; the Analytics page renders all four tabs with and without runs and without `results.csv`.
21. **Boot (`@slow`):** `scripts/check_deploy.py` starts `streamlit run app/Home.py` headlessly and receives `ok` from `/_stcore/health` within 30 s.

---

## 15. Acceptance Criteria

1. **Requirement traceability:** every PRD ID below is implemented and has at least one test:

| PRD ID | Page / function | Tests |
| :--- | :--- | :--- |
| UI-D1…D6 | Data page, `data_service`, weights panel | 1–4, 8, 20 |
| UI-S1…S6 | Solve page, `solve_service`, `registry` | 5–8, 15, 20 |
| UI-V1…V6 | View page, `view_service`, `explain_event` | 9–12, 17, 20 |
| PRD §5.4 steps 1–11 | Re-schedule page, `repair_service`, `VersionStore` | 13, 20 |
| PRD §6.1 run record, fairness | `registry`, `fairness` | 15, 16 |
| Analytics (PRD §6.3 interactive figures) | Analytics page | 14, 20 |

2. **No logic in the GUI:** the static tests (18, 19) pass; every displayed cost, violation count and note originates from `evaluate`, `verify`, `repair` or `explain_event`.
3. **Stop works:** a running solve stopped from the UI returns a verified best-so-far result within one callback interval (test 6, plus a manual check on base with GA and SA recorded in `docs/decisions.md`).
4. **Safety:** uploads are whitelisted and size-capped; ZIP path traversal and zip bombs are refused; grid HTML is escaped (tests 1, 10).
5. **Honest validity:** the "Verified" badge appears only for a timetable that passed `verify` in the current state (test 12, plus page smoke test).
6. **Reproducibility:** a GUI run re-run from its record (same dataset fingerprint, params, seed, evaluation-budget mode) reproduces the same placements (test 15 plus a round-trip check through the controller).
7. **Demo-ready:** the five-minute script from PRD §9 works end to end on `data/demo_defects.zip` -> `data/demo_fixed.zip`, SA and GA runs, three views, CSV export, a teacher disruption with repair, diff, apply and undo; verified once on the **hosted** instance and on a local machine, with timings noted.
8. **Hosted mode** works: the live link loads, a sample solve completes within the capped budget, and the caps are visible to the user; `scripts/check_deploy.py` passes.
9. `pytest` passes the full suite (Specs 1–5 tests plus the new files; slow tests may be excluded with `-m "not slow"`).
10. Every public function in `app/services/`, `registry.py`, `fairness.py` and `explain.py` has a docstring explaining **why** the design choice was made (viva readiness).

---

## 16. Suggested Implementation Order

1. Spec additions of §3: `explain_event` (+ tests 17), robustness checks for Spec 1 (+ test 1 parts), dependency pins, `config.py`, `state.py`.
2. `registry.py` and `fairness.py` with tests 15–16 (pure code; unblocks the Solve and Analytics pages).
3. `data_service.py` + the Data page; tests 1–4 and the page smoke test; `scripts/make_demo_assets.py`.
4. `solve_service.py` (`PARAM_SPECS`, `RunController`, `RunManager`, comparison) + the Solve page; tests 5–8; verify Stop manually.
5. `view_service.py` + the View page (grid, escape, exports, badge); tests 9–12.
6. `repair_service.py` + the Re-schedule page; test 13.
7. `analytics_service.py` + the Analytics page (empty-state first, Spec 7 figures later); test 14.
8. Static guards (18–19), `AppTest` smoke tests (20), boot check (21), `scripts/check_deploy.py`.
9. Deploy to Streamlit Community Cloud, run the demo script on the live link, record timings and any hosted caps in `docs/decisions.md`; update `README.md` and `CONTEXT.md` §8.

---

## 17. Decisions Made in This Spec (reversible; log in `docs/decisions.md`)

| # | Decision | Default | Why / how to change |
| :--- | :--- | :--- | :--- |
| U1 | Logic in `app/services/` (no Streamlit import), thin pages | enforced by AST test | Testability; FastAPI wrapper stays possible |
| U2 | Background thread + fragment polling instead of an in-script callback | thread, 0.5 s polling | Stop cannot work with an inline run; deviates from PRD wording, not from its intent |
| U3 | Hosted mode caps and wall-clock default | 60 s cap, one concurrent run | Free-tier CPU/RAM; `config.py` constants |
| U4 | Registry and fairness modules created in `timetabler/experiments/` by this spec | signatures frozen for Spec 7 | The GUI needs them first |
| U5 | Hover = native tooltip; click = selectable event list | n/a | Streamlit cannot capture clicks in raw HTML |
| U6 | `explain_event`: exact for separable terms, context notes for the rest | n/a | Avoids false precision |
| U7 | Applying a repair replaces the session `Dataset`/`Problem` with the disrupted ones | undo restores | Later solves must respect the disruption |
| U8 | One audited HTML renderer with escaping | single `unsafe_allow_html` | Uploaded text is untrusted |
| U9 | "Run both" is sequential, same budget mode | n/a | Fair comparison without CPU contention |
| U10 | Demo assets (`demo_defects.zip`, `demo_fixed.zip`) generated by a script | in `data/` | Makes the video segment reproducible |
| U11 | Manual edit is an optional selectbox editor with delta preview (P2) | skipped unless time remains | Drag-and-drop is not feasible in Streamlit |

---

## 18. Handoff Notes for Spec 7 and the Deliverables

- **Spec 7 (Experiments):** reuse `registry.RunRecord` / `save_run` (with `source="experiment"`) and `dataset_fingerprint`; build `results.csv` from run records and history CSVs; extend `fairness.py` rather than re-implementing it; the Analytics "Experiments" tab reads Spec 7's `results/results.csv` and figure files; the same colours for GA and SA must come from one palette constant shared with `app/config.py` (put it in `timetabler/experiments/style.py` when Spec 7 is written and import it from both).
- **Demo video:** follow the PRD §9 script; record on the hosted instance if it is stable, otherwise locally and show the live link separately; use `data/demo_defects.zip` then `data/demo_fixed.zip`; pre-seed one run so the disruption segment does not wait for a solve.
- **Report:** screenshots of the Data (validation), Solve (live convergence + result card), View (grid + verified badge), Re-schedule (diff) and Analytics pages; cite the run IDs shown in the app for the figures that came from GUI runs.

---

## 19. Known Risks

| Risk | Why it matters | Mitigation in this spec |
| :--- | :--- | :--- |
| Streamlit rerun semantics (thread vs script) | Subtle bugs: lost progress, stale state, orphan threads | Controller owns all run state; worker never touches `st.*`; `sync=True` mode and `AppTest` cover the logic; fragment polling stops when the run ends |
| Hosted CPU is about 2x slower and shared | SA at 75k evaluations may not finish in the time cap; results differ from local | Wall-clock budget by default when hosted, caps, achieved evaluations/s shown, non-determinism flagged in the result card |
| Free-tier memory (about 1 GB) and cold starts | The live link must work during grading | Load the sample dataset lazily, keep one run at a time, `check_deploy.py`, test the link the day before submission |
| Untrusted CSV text in HTML | XSS through course titles | Single escaped renderer, test with `<script>` titles, AST guard on `unsafe_allow_html` |
| Upload abuse (zip bombs, traversal) | Crash or file write outside the sandbox | Whitelist, size and uncompressed caps, traversal test, Spec 1 robustness checks |
| Wrong or stale "Verified" badge | Undermines the central claim | Verification recomputed on every solution change; badge only from `is_feasible` |
| `explain_event` cost on hover for large views | Slow page | Only the visible entity's events (about 15) are explained; results cached per solution fingerprint |
| Spec 7 not yet written | Analytics "Experiments" tab has no contract | Empty-state design and a named handoff (results path, shared palette); the tab is the only page that depends on Spec 7 |
| Run records accumulate on disk | Slow listing, clutter | List only the newest 200 by default; records are small; deletion is a manual file operation (documented) |
