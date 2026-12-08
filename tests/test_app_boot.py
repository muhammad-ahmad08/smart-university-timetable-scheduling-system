"""Real Streamlit process boot check (slow)."""

from __future__ import annotations

import pytest

from scripts.check_deploy import check_deploy


@pytest.mark.slow
def test_streamlit_health_endpoint() -> None:
    assert check_deploy(timeout_s=30.0)
