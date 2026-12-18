"""demo_retry_flow: task retries, flow retry, cached step, failure hook and resume."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.orchestration import demo_retry


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Counts the runs of the expensive step (it sleeps once per run) without sleeping."""
    calls: list[float] = []
    monkeypatch.setattr(demo_retry, "time", SimpleNamespace(sleep=calls.append))
    monkeypatch.setattr(
        demo_retry,
        "flaky_service_call",
        demo_retry.flaky_service_call.with_options(retry_delay_seconds=0),
    )
    return calls


def fast(flow_retries: int = 1):  # type: ignore[no-untyped-def]
    return demo_retry.demo_retry_flow.with_options(retries=flow_retries, retry_delay_seconds=0)


def test_flaky_call_succeeds_after_task_retries(sleeps: list[float]) -> None:
    result = fast()(flaky_failures=2, failing_attempts=0)
    assert result["service"] == "answered on attempt 3"


def test_flow_retry_resumes_after_the_cached_step(sleeps: list[float]) -> None:
    result = fast()(flaky_failures=0, failing_attempts=1)
    assert result["fragile"] == "succeeded on flow run attempt 2"
    assert len(sleeps) == 1  # the expensive step ran once: the retry read it from the cache


def test_too_many_failures_fail_the_run_and_call_the_hook(
    sleeps: list[float], failure_dir: Path
) -> None:
    state = fast()(flaky_failures=0, failing_attempts=2, return_state=True)
    assert state.is_failed()
    assert isinstance(state.result(raise_on_failure=False), demo_retry.DemoFailure)
    (summary,) = failure_dir.glob("*demo-retry-flow*.md")
    text = summary.read_text(encoding="utf-8")
    assert "DemoFailure" in text and "How to resume" in text
