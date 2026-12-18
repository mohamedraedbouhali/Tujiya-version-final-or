"""Shared pieces: running a command, telling transient errors apart, the deployments."""

from __future__ import annotations

import sys

import pytest

from src.orchestration import common, serve
from src.orchestration.errors import (
    ApiUnavailable,
    CommandFailed,
    CommandTimeout,
    DriftDetected,
    DvcLockBusy,
    KaggleRunMissing,
    ServiceUnreachable,
    is_transient,
)


def test_run_command_streams_and_returns_the_output() -> None:
    seen: list[str] = []
    result = common.run_command(
        [sys.executable, "-c", "print('one'); print('two')"], timeout=60, log=seen.append
    )
    assert result.returncode == 0
    assert seen == ["one", "two"]
    assert result.tail(1) == "two"


def test_run_command_raises_on_a_non_zero_exit() -> None:
    with pytest.raises(CommandFailed) as error:
        common.run_command([sys.executable, "-c", "print('boom'); raise SystemExit(3)"])
    assert error.value.returncode == 3
    assert "boom" in str(error.value)


def test_run_command_kills_a_command_past_its_budget() -> None:
    with pytest.raises(CommandTimeout):
        common.run_command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)


@pytest.mark.parametrize(
    ("output", "kind"),
    [
        ("ERROR: Unable to acquire lock. Most likely another DVC process is running", DvcLockBusy),
        ("WARN Utils: Failed to connect to master spark-master:7077", ServiceUnreachable),
        ("Max retries exceeded with url: /api/2.0/mlflow", ServiceUnreachable),
        ("KeyError: 'label'", CommandFailed),
    ],
)
def test_classify_failure(output: str, kind: type) -> None:
    assert type(common.classify_failure("cmd", 1, [output])) is kind


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (DvcLockBusy("dvc repro", 1), True),
        (ServiceUnreachable("dvc repro", 1), True),
        (ApiUnavailable("503"), True),
        (CommandFailed("dvc repro", 1), False),
        (DriftDetected("psi"), False),
        (KaggleRunMissing("none"), False),
        (ValueError("x"), False),
        (None, False),
    ],
)
def test_only_transient_errors_are_retried(error: BaseException | None, transient: bool) -> None:
    assert is_transient(error) is transient


def test_deployments_and_their_schedules() -> None:
    found = {d.name: d for d in serve.deployments()}
    assert set(found) == {"daily-drift", "weekly-data", "manual-retraining", "demo-retry"}
    assert [s.schedule.cron for s in found["daily-drift"].schedules] == ["0 6 * * *"]
    assert [s.schedule.cron for s in found["weekly-data"].schedules] == ["0 2 * * 0"]
    assert not found["manual-retraining"].schedules  # started by a person only
