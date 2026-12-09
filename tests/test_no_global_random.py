"""Static guard against hidden, unseeded global randomness in Specs 2-3."""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RANDOM_MODULES = (
    ROOT / "timetabler/model",
    ROOT / "timetabler/constraints",
    ROOT / "timetabler/solvers",
    ROOT / "timetabler/repair",
    ROOT / "timetabler/experiments",
)
ALLOWED_RANDOM_CALLS = {"Random", "default_rng", "Generator", "SeedSequence"}


def _dotted_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted_name(node.value)}.{node.attr}"
    return ""


def test_no_unseeded_global_random_calls() -> None:
    violations: list[str] = []
    for directory in RANDOM_MODULES:
        for path in sorted(directory.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            numpy_names = {"numpy"}
            random_names = {"random"}
            imported_random_functions: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "numpy":
                            numpy_names.add(alias.asname or "numpy")
                        elif alias.name == "random":
                            random_names.add(alias.asname or "random")
                elif isinstance(node, ast.ImportFrom) and node.module == "random":
                    imported_random_functions.update(
                        alias.asname or alias.name for alias in node.names if alias.name != "Random"
                    )
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                dotted = _dotted_name(node.func)
                parts = dotted.split(".")
                if len(parts) >= 3 and parts[0] in numpy_names and parts[1] == "random":
                    if parts[-1] not in ALLOWED_RANDOM_CALLS:
                        violations.append(f"{path}:{node.lineno} calls {dotted}")
                if len(parts) >= 2 and parts[0] in random_names and parts[-1] not in ALLOWED_RANDOM_CALLS:
                    violations.append(f"{path}:{node.lineno} calls {dotted}")
                if isinstance(node.func, ast.Name) and node.func.id in imported_random_functions:
                    violations.append(f"{path}:{node.lineno} calls imported random function {node.func.id}")
    assert not violations, "unseeded global randomness found:\n" + "\n".join(violations)
