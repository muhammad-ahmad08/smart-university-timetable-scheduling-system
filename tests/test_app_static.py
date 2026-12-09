"""Static security and import-boundary checks for Spec 6."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module


def test_app_services_do_not_import_streamlit() -> None:
    violations = []
    for path in sorted((ROOT / "app/services").rglob("*.py")):
        for line, module in _imports(path):
            if module == "streamlit" or module.startswith("streamlit."):
                violations.append(f"{path}:{line} imports {module}")
    assert not violations


def test_app_uses_only_public_timetabler_exports() -> None:
    violations = []
    for path in sorted((ROOT / "app").rglob("*.py")):
        for line, module in _imports(path):
            if module.startswith("timetabler.") and module.count(".") > 1:
                violations.append(f"{path}:{line} deep-imports {module}")
    assert not violations


def test_only_audited_grid_renderer_uses_unsafe_html() -> None:
    sites = []
    for path in sorted((ROOT / "app").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for line, content in enumerate(text.splitlines(), start=1):
            if "unsafe_allow_html" in content:
                sites.append((path.relative_to(ROOT).as_posix(), line))
    assert len(sites) == 1
    assert sites[0][0] == "app/components.py"


def test_timetabler_core_does_not_import_app_dependencies() -> None:
    forbidden = {"streamlit", "plotly", "matplotlib"}
    allowed = {(ROOT / "timetabler/experiments/analysis/figures.py").resolve()}
    violations = []
    for path in sorted((ROOT / "timetabler").rglob("*.py")):
        if path.resolve() in allowed:
            continue
        for line, module in _imports(path):
            if module.split(".", 1)[0] in forbidden:
                violations.append(f"{path}:{line} imports {module}")
    assert not violations


def test_app_has_no_pickle_or_dynamic_code_execution() -> None:
    forbidden = {"pickle", "eval", "exec"}
    violations = []
    for path in sorted((ROOT / "app").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden:
                violations.append(f"{path}:{node.lineno} calls {node.func.id}")
        for line, module in _imports(path):
            if module.split(".", 1)[0] == "pickle":
                violations.append(f"{path}:{line} imports pickle")
    assert not violations
