# Intelligent University Timetable Scheduling

Assignment 3 (Complex Computing Problem) — automated university timetable
scheduling with a Genetic Algorithm and Simulated Annealing.

The repository implements **Spec 1** and the core **Spec 2** timetable model:
deterministic event expansion, legal domains, solution/move primitives,
constraint evaluation and independent verification. Solver specs are still
future work.

## Setup

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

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
- move/delta purity and seeded initialization.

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
