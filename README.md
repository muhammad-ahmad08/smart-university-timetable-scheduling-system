# 🗓️ Intelligent University Timetable Scheduling

**Assignment 3 (Complex Computing Problem)** — a program that automatically
builds a university weekly timetable: it assigns every course, section,
teacher, and room to a time slot so that **no two classes clash**.

It builds the timetable with two methods written from scratch:

- **Genetic Algorithm (GA)** — keeps the best timetables, mixes them, and keeps improving them.
- **Simulated Annealing (SA)** — starts from a timetable and gradually improves it by trying small changes.

Both methods share the same rules, the same scoring, and the same independent
double-check, so their results can be compared fairly. If something changes
later (e.g. a teacher becomes unavailable), a **repair engine** fixes the
timetable while changing as little as possible.

> **New here?** You only need the [Quick start](#quick-start-easiest-way) below.
> Everything after that is for developers.

## Words used in this project

| Word | Meaning |
|---|---|
| **Hard rule** | Must never be broken. Breaking one = invalid timetable (e.g. two classes in the same room at the same time). A good result has **0 hard violations**. |
| **Soft rule** | Should be respected when possible (e.g. avoid long gaps between classes). These add a *penalty score* — lower is better. |
| **Dataset** | The input files (courses, teachers, rooms, …) describing what needs to be scheduled. Ready-made ones are in `data/`. |
| **Seed** | A number that makes the program's choices repeatable. Same seed → same result. |
| **Verify** | An independent re-check that a finished timetable really breaks no hard rules. |

---

## Quick start (easiest way)

You need **Python 3.11 or newer** ([python.org](https://www.python.org/downloads/)).
Then, in a terminal, run:

```bash
# 1. Get the code and enter the folder
git clone https://github.com/muhammad-ahmad08/smart-university-timetable-scheduling-system.git
cd smart-university-timetable-scheduling-system

# 2. Create an isolated environment (one-time setup)
python -m venv .venv

# 3. Activate it
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows (PowerShell/CMD)

# 4. Install the required packages (one-time setup)
pip install -r requirements.txt

# 5. Start the app
streamlit run app/Home.py
```

Open **http://localhost:8501** in your browser. The app walks you through five steps:

| Step | Page | What you do |
|---|---|---|
| 1 | **Data** | Load the ready-made dataset in `data/base` (or upload your own `.zip`), check it validates, pick rule weights. |
| 2 | **Solve** | Choose **GA** or **SA**, set a time budget, start. You can stop a run early — the best timetable so far is kept. |
| 3 | **View & Export** | See the timetable as a grid (by section, teacher, or room), check it is verified ✅, and download it. |
| 4 | **Re-schedule** | Simulate a disruption (teacher unavailable, room closed) and repair it with the fewest changes. |
| 5 | **Analytics** | Compare saved runs, teacher fairness, and room usage. |

Saved runs are stored under `runs/`. Trial files for the upload demo
(`data/demo_defects.zip` — a dataset with deliberate errors, and
`data/demo_fixed.zip` — the corrected version) can be regenerated any time with:

```bash
python scripts/make_demo_assets.py
```

### Just want to confirm it works?

```bash
python scripts/check_deploy.py   # starts the app headlessly and checks it responds
pytest -m "not slow"             # runs the fast automated tests
```

---

## For developers

### Project layout

```text
app/            Streamlit GUI (5 pages) — no scheduling logic lives here
timetabler/     All scheduling logic (no ready-made solver libraries allowed)
  data/         Load, validate, and generate datasets (Spec 1)
  model/        Turn a dataset into events and allowed slots (Spec 2)
  constraints/  Hard/soft rules, scoring, and independent verification (Spec 2)
  solvers/      Genetic Algorithm (Spec 3) and Simulated Annealing (Spec 4)
  repair/       Fix a disrupted timetable with minimal changes (Spec 5)
  experiments/  Run registry and the E1–E9 experiment pipeline (Specs 6–7)
data/           Ready-made datasets: base, scaled_50, scaled_150
scripts/        Profiling and demo helpers (run manually, not part of tests)
tests/          Automated tests
specs/          One document per spec (1–7)   docs/decisions.md — recorded decisions
```

### Datasets

Regenerate the built-in datasets (deterministic — same seed, same files):

```bash
python -m timetabler.data.generator
```

| Folder | Size | Contents |
|---|---|---|
| `data/base/` | 100% | 105 courses, 16 sections, 36 teachers, 13 rooms |
| `data/scaled_50/` | 50% | Half-size version, for quick tests |
| `data/scaled_150/` | 150% | Larger version, for stress tests |

Each folder holds CSVs plus a `config.json` and its own `data_description.md`.
A dataset can be loaded from a folder or a `.zip`. Validation reports **all**
problems at once; the dataset is `None` if it contains any error:

```python
from timetabler.data import load_dataset

dataset, report = load_dataset("data/base")
print(report.is_valid, report.error_count, report.warn_count, report.info_count)
```

### Solve from Python (no GUI)

```python
from timetabler.data import load_dataset
from timetabler.model import build_problem, verify
from timetabler.solvers import solve      # GA
from timetabler.solvers import solve_sa   # SA (same signature)

dataset, report = load_dataset("data/base")
if dataset is None:
    raise ValueError(report)
problem = build_problem(dataset)

result = solve(problem, {"population": 50, "time_budget_s": 60}, seed=0)
print(result.stop_reason)                 # why it stopped, e.g. "time_budget"
print(result.best_cost.hard_violations)   # 0 means a valid timetable
print(result.best_cost.total)             # soft-penalty score (lower is better)
print(result.verification.is_feasible)    # independent re-check

sa_result = solve_sa(problem, {}, seed=0) # defaults in sa.DEFAULT_PARAMS
```

Both solvers accept a `callback` (`ProgressEvent` → return `False` to stop
early), a wall-clock or evaluation budget, and `solve_from(...)` warm starts
from an existing population/solution. Stop reasons: `max_generations`,
`time_budget`, `max_evaluations`, `stagnation`, `callback_stop`. Full parameter
defaults are in `solvers.DEFAULT_PARAMS` / `sa.DEFAULT_PARAMS` and
`docs/decisions.md`.

### Repair a disruption (Spec 5)

```python
from timetabler.repair import repair, teacher_unavailable, diff_to_csv, VersionStore

disruption = teacher_unavailable(dataset, "Faculty 07", days=["Tue"])
result = repair(problem, solution, disruption, seed=0)
print(result.status)        # repaired / partial / impossible / no_op
print(result.moved_count)   # how many classes had to move
print(diff_to_csv(result.changes))
```

Repair tries, in order: simple local moves → moving a few classes out of the
way → a bounded search. Classes that don't need to move stay exactly where
they were. `VersionStore` keeps undo/redo history of repaired timetables.

### Tests

```bash
pytest                    # full suite (includes one ~60s integration test)
pytest -m "not slow"      # fast suite only
```

Coverage includes data loading/validation, rule scoring vs. independent
verification, both solvers, repair, the GUI services, and the experiment
pipeline. `tests/test_no_forbidden_imports.py` enforces the assignment rule
that core logic is written from scratch (no OR-Tools, PuLP, DEAP, etc. in
`timetabler/`; SciPy is used only for statistics in experiments).

### Experiments (Spec 7)

The reproducible E1–E9 experiment pipeline lives in `timetabler/experiments/`:

```bash
python -m timetabler.experiments preflight --results-dir results
python -m timetabler.experiments run --suite all --workers 4
python -m timetabler.experiments verify-results --results-dir results
python -m timetabler.experiments replay --n 3 --results-dir results
python -m timetabler.experiments report-pack --results-dir results
```

Add `--dry-run` to only print task counts, or `--smoke` for a short rehearsal
into `results_smoke/`. A normal run refuses to start on a dirty git tree or
changed solver code unless `--allow-dirty` is passed. Outputs (CSVs, tables
T0–T9, figures F1–F9, `analysis_report.md`, run records) land in `results/`;
`report-pack` copies the report assets into `results/report/`.

### Profiling (manual, not part of the tests)

```bash
python scripts/profile_ga.py --time-budget 60
python scripts/profile_sa.py --time-budget 60 --budget-seeds 3 --seeds 10 --jobs 8
python scripts/profile_repair.py
```

Measured results and the reasoning behind the chosen defaults are recorded in
`docs/decisions.md`.

### Configuration

| Environment variable | Effect |
|---|---|
| `TIMETABLER_RUNS_DIR` | Where run records are saved (default: `runs/`) |
| `TIMETABLER_HOSTED=1` | Hosted mode: caps time/evaluation budgets, one run at a time |

On hosted deployments `runs/` is temporary — download any records you need.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python: command not found` | Install Python 3.11+ from python.org (tick “Add to PATH” on Windows), then reopen the terminal. |
| `No module named 'streamlit'` / `timetabler` | The environment isn't activated. Run `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS/Linux), then reinstall: `pip install -r requirements.txt`. |
| `Port 8501 is already in use` | Another copy of the app is running, or use a free port: `streamlit run app/Home.py --server.port 8502`. |
| Dataset fails validation | Read the error list on the **Data** page — it names every bad row. `data/demo_defects.zip` is a built-in example of a broken dataset. |
| A run seems stuck | Solvers stop at their time/evaluation budget; use **Stop** on the Solve page to keep the best result so far. Lower the budget or use `data/scaled_50` for quicker runs. |
| Saved runs disappeared after a restart | On hosted deployments storage is temporary. Download records from the app before closing, or set `TIMETABLER_RUNS_DIR` to a persistent folder. |

## Further reading

- `specs/` — the design of each part (Specs 1–7)
- `docs/decisions.md` — recorded assumptions and measured results
- `CONTEXT.md` — project rules and frozen interfaces for contributors
- `data/data_description.md` — dataset schema and anonymisation notes
