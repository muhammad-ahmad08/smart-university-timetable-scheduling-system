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


def test_repair_uses_only_public_package_apis() -> None:
    """Repair must not deep-import model/constraints/solvers/data internals."""

    prefixes = (
        "timetabler.model.",
        "timetabler.constraints.",
        "timetabler.solvers.",
        "timetabler.data.",
    )
    violations: list[str] = []
    for path in sorted((PACKAGE_ROOT / "repair").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.startswith(prefixes):
                violations.append(f"{path}:{node.lineno} deep-imports {node.module}")
    assert not violations, "repair deep imports found:\n" + "\n".join(violations)


def test_solvers_use_only_public_model_and_constraint_apis() -> None:
    """Solvers must import through ``timetabler.model`` / ``timetabler.constraints``."""

    violations: list[str] = []
    for path in sorted((PACKAGE_ROOT / "solvers").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if node.module.startswith("timetabler.model.") or node.module.startswith("timetabler.constraints."):
                violations.append(f"{path}:{node.lineno} deep-imports {node.module}")
    assert not violations, "solver deep imports found:\n" + "\n".join(violations)


def test_scipy_is_confined_to_experiment_statistics() -> None:
    """PRD allows scipy only for statistical tests in one analysis module."""

    allowed = (PACKAGE_ROOT / "experiments" / "analysis" / "stats.py").resolve()
    violations: list[str] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if path.resolve() == allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            if any(_top_level(module) == "scipy" for module in modules):
                violations.append(f"{path}:{node.lineno} imports scipy")
    assert not violations, "scipy must only be imported by analysis/stats.py:\n" + "\n".join(violations)
