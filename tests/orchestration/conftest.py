"""Prefect flows run against a temporary local Prefect server (SQLite in a temporary folder).

No network and no real command: every test replaces `run_command` and the HTTP call with fakes.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from prefect.settings import (
    PREFECT_LOCAL_STORAGE_PATH,
    PREFECT_LOGGING_TO_API_ENABLED,
    temporary_settings,
)
from prefect.testing.utilities import prefect_test_harness


@pytest.fixture(scope="session", autouse=True)
def prefect_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    storage = tmp_path_factory.mktemp("prefect-results")
    with (
        temporary_settings(
            {PREFECT_LOCAL_STORAGE_PATH: storage, PREFECT_LOGGING_TO_API_ENABLED: False}
        ),
        prefect_test_harness(server_startup_timeout=120),
    ):
        yield


@pytest.fixture(autouse=True)
def failure_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The failure summaries of the on_failure hook go to a temporary folder."""
    from src.orchestration import common

    folder = tmp_path / "orchestration-logs"
    monkeypatch.setattr(common, "FAILURE_DIR", folder)
    return folder
