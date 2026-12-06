# Intelligent University Timetable Scheduling

Assignment 3 (Complex Computing Problem) — automated university timetable
scheduling with a Genetic Algorithm and Simulated Annealing.

This repository currently implements **Spec 1: Core Data Models, Synthetic
Dataset Generator & Validation Loader**.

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
- the generator CLI.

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

The next spec builds `Problem`/`Solution`, event expansion, domains and the
shared constraint evaluator on top of this `Dataset`.
