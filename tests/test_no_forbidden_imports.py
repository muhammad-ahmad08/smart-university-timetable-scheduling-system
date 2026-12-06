"""Static AST guard: the core package must not import an off-the-shelf solver."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "timetabler"

FORBIDDEN_MODULES = {
    "ortools",
    "pulp",
    "deap",
    "pymoo",
    "simanneal",
    "python_constraint",
    "constraint",
    "optuna",
    "z3",
    "cvxpy",
}


def _top_level(module: str | None) -> str:
    if not module:
        return ""
    return module.split(".", 1)[0]


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _top_level(alias.name) in FORBIDDEN_MODULES:
                    found.append(f"{path}:{node.lineno} imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if _top_level(node.module) in FORBIDDEN_MODULES:
                found.append(f"{path}:{node.lineno} imports from {node.module}")
    return found


def test_no_forbidden_solver_imports() -> None:
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        violations.extend(_violations(path))
    assert not violations, "forbidden solver imports found:\n" + "\n".join(violations)
