"""drift_check_flow: routing of the drift, retries of the API call, alert on drift."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from src.orchestration import drift_check
from src.orchestration.drift_check import DriftSummary, route_drift, summarize
from src.orchestration.errors import DriftDetected

API = "http://api.test"


def feature(name: str, psi: float | None, pvalue: float | None = 0.001) -> dict[str, Any]:
    return {
        "feature": name,
        "psi": psi,
        "ks_statistic": None if psi is None else 0.3,
        "ks_pvalue": None if psi is None else pvalue,
        "status": "insufficient" if psi is None else "ok",
    }


def report(*psis: float | None, status: str = "ok", window: int = 120) -> dict[str, Any]:
    return {
        "status": status,
        "window_size": window,
        "features": [feature(f"stat_{i}", p) for i, p in enumerate(psis)],
    }


THRESHOLDS = {"psi_drift": 0.25, "psi_warning": 0.1, "ks_alpha": 0.01}


def summary(
    psi: float | None, pvalue: float | None = 0.001, api_status: str = "ok"
) -> DriftSummary:
    features = [feature("brightness", psi, pvalue)]
    return DriftSummary(api_status, 100, psi, "brightness", 0.2, pvalue, features)


@pytest.mark.parametrize(
    ("psi", "pvalue", "api_status", "expected"),
    [
        (0.02, 0.001, "ok", "ok"),
        (0.10, 0.001, "warning", "warning"),  # psi_warning reached, significant KS
        (0.249, 0.001, "warning", "warning"),
        (0.25, 0.001, "drift", "drift"),  # psi_drift reached, significant KS: alert
        (0.80, 0.001, "drift", "drift"),
        # A large PSI that the KS test does not confirm is noise (a real window of camera
        # photos: megapixels PSI 0.309, few distinct values): no alert, like the API.
        (0.309, 0.2, "ok", "ok"),
        (0.15, 0.05, "ok", "ok"),
        (None, None, "insufficient", "insufficient"),  # fewer photos than min_samples
        (None, None, "unavailable", "unavailable"),  # the API has no reference file
    ],
)
def test_route_drift(
    psi: float | None, pvalue: float | None, api_status: str, expected: str
) -> None:
    assert route_drift(summary(psi, pvalue, api_status), THRESHOLDS) == expected


def test_route_drift_uses_the_most_shifted_significant_statistic() -> None:
    found = summarize(
        {
            "status": "drift",
            "window_size": 200,
            "features": [feature("megapixels", 0.9, pvalue=0.3), feature("sharpness", 0.4)],
        }
    )
    assert route_drift(found, THRESHOLDS) == "drift"
    assert [f["feature"] for f in drift_check.shifted(found, 0.25, 0.01)] == ["sharpness"]


def test_summarize_keeps_the_largest_psi_and_smallest_pvalue() -> None:
    found = summarize(report(0.05, 0.31, None, 0.12))
    assert found.max_psi == pytest.approx(0.31)
    assert found.max_psi_feature == "stat_1"
    assert found.min_ks_pvalue == pytest.approx(0.001)
    assert len(found.features) == 4


class FakeApi:
    """Answers GET /monitoring/drift from a list of responses or exceptions, in order."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, url: str) -> httpx.Response:
        assert url == f"{API}/monitoring/drift"
        answer = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer, text="error")
        return httpx.Response(200, json=answer)


@pytest.fixture
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same retry rules, without waiting between attempts."""
    fast = drift_check.fetch_drift_report.with_options(
        retry_delay_seconds=0, retry_jitter_factor=None
    )
    monkeypatch.setattr(drift_check, "fetch_drift_report", fast)


@pytest.mark.usefixtures("fast_retries")
def test_flow_completes_without_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drift_check, "http_get", FakeApi(report(0.02, 0.05)))
    result = drift_check.drift_check_flow(API)
    assert result["route"] == "ok"
    assert result["max_psi"] == pytest.approx(0.05)


@pytest.mark.usefixtures("fast_retries")
def test_flow_fails_with_a_clear_alert_on_drift(
    monkeypatch: pytest.MonkeyPatch, failure_dir: Path
) -> None:
    monkeypatch.setattr(drift_check, "http_get", FakeApi(report(0.02, 0.4)))
    state = drift_check.drift_check_flow(API, return_state=True)
    assert state.is_failed()
    error = state.result(raise_on_failure=False)
    assert isinstance(error, DriftDetected)
    assert "'stat_1' PSI 0.400" in str(error)
    assert "psi_drift 0.25" in str(error) and "ks_alpha 0.01" in str(error)
    # The on_failure hook wrote a readable summary of the failure.
    (written,) = failure_dir.glob("*drift-check*.md")
    assert "DriftDetected" in written.read_text(encoding="utf-8")


@pytest.mark.usefixtures("fast_retries")
def test_flow_never_starts_a_retraining(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.orchestration import retraining

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("drift_check_flow must not start retraining_flow")

    monkeypatch.setattr(retraining, "retraining_flow", forbidden)
    monkeypatch.setattr(drift_check, "http_get", FakeApi(report(0.9)))
    assert drift_check.drift_check_flow(API, return_state=True).is_failed()


@pytest.mark.usefixtures("fast_retries")
def test_api_call_is_retried_on_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(httpx.ConnectError("refused"), 503, report(0.01))
    monkeypatch.setattr(drift_check, "http_get", api)
    assert drift_check.drift_check_flow(API)["route"] == "ok"
    assert api.calls == 3  # two failures, then the answer


@pytest.mark.usefixtures("fast_retries")
def test_api_call_gives_up_after_the_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(httpx.ConnectError("refused"))
    monkeypatch.setattr(drift_check, "http_get", api)
    assert drift_check.drift_check_flow(API, return_state=True).is_failed()
    assert api.calls == 4  # 1 attempt + 3 retries


@pytest.mark.usefixtures("fast_retries")
def test_a_client_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeApi(404)
    monkeypatch.setattr(drift_check, "http_get", api)
    assert drift_check.drift_check_flow(API, return_state=True).is_failed()
    assert api.calls == 1


@pytest.mark.usefixtures("fast_retries")
def test_a_failed_artifact_does_not_fail_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("artifact store down")

    monkeypatch.setattr(drift_check, "create_markdown_artifact", broken)
    monkeypatch.setattr(
        drift_check,
        "publish_artifact",
        drift_check.publish_artifact.with_options(retry_delay_seconds=0),
    )
    monkeypatch.setattr(drift_check, "http_get", FakeApi(report(0.02)))
    assert drift_check.drift_check_flow(API)["route"] == "ok"
