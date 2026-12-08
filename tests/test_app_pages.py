"""Streamlit AppTest smoke checks for every page's empty state."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "path",
    [
        ROOT / "app" / "Home.py",
        ROOT / "app" / "pages" / "1_Data.py",
        ROOT / "app" / "pages" / "2_Solve.py",
        ROOT / "app" / "pages" / "3_View_and_Export.py",
        ROOT / "app" / "pages" / "4_Re-schedule.py",
        ROOT / "app" / "pages" / "5_Analytics.py",
    ],
)
def test_each_page_runs_without_exception(path: Path) -> None:
    app = AppTest.from_file(str(path), default_timeout=20).run()
    assert not app.exception, [exception.message for exception in app.exception]


def test_data_page_loads_sample() -> None:
    app = AppTest.from_file(str(ROOT / "app" / "pages" / "1_Data.py"), default_timeout=30).run()
    button = next(button for button in app.button if button.label == "Load sample dataset")
    button.click().run(timeout=30)
    assert not app.exception, [exception.message for exception in app.exception]
    assert app.session_state["app"].dataset_id == "base"
