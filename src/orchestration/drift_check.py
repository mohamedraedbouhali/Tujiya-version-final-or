"""Flow `drift_check_flow`: ask the API for the data drift of the scanned photos, alert on drift.

The API computes the drift (backend/app/drift.py, GET /monitoring/drift: KS test and PSI of
eight statistics of the last scanned photos against the reference photos). This flow reads it,
logs PSI and KS, and fails with `DriftDetected` when a statistic has a PSI of at least
`drift.psi_drift` with a KS p-value below `drift.ks_alpha` (params.yaml): the API's own
definition, so the flow and the Monitoring page never disagree. It never starts a retraining
by itself: retraining_flow is started by a person.

Run once: `python -m src.orchestration.drift_check` (served daily by src/orchestration/serve.py).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import httpx
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.tasks import exponential_backoff

from src.orchestration.common import load_params, retry_only_transient, write_failure_summary
from src.orchestration.errors import ApiRequestRejected, ApiUnavailable, DriftDetected

API_URL = os.environ.get("TUJYA_API_URL", "http://127.0.0.1:8000")

Route = Literal["unavailable", "insufficient", "ok", "warning", "drift"]


@dataclass
class DriftSummary:
    """The numbers the decision is made on: largest PSI, smallest KS p-value, per statistic."""

    api_status: str
    window_size: int
    max_psi: float | None
    max_psi_feature: str | None
    max_ks_statistic: float | None
    min_ks_pvalue: float | None
    features: list[dict[str, Any]] = field(default_factory=list)


def http_get(url: str) -> httpx.Response:
    return httpx.get(url, timeout=30)


@task(
    name="fetch-drift-report",
    # The API may be restarting (docker compose up, a new image): retry 3 times with a growing
    # delay (10 s, 20 s, 40 s, plus jitter). retry_only_transient retries a refused connection,
    # a timeout or a 5xx, not a 4xx: a bad request stays bad.
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=10),
    retry_jitter_factor=0.5,
    retry_condition_fn=retry_only_transient,
    timeout_seconds=60,
)
def fetch_drift_report(api_url: str) -> dict[str, Any]:
    url = f"{api_url.rstrip('/')}/monitoring/drift"
    try:
        response = http_get(url)
    except httpx.HTTPError as error:
        raise ApiUnavailable(f"GET {url}: {type(error).__name__}: {error}") from error
    if response.status_code >= 500:
        raise ApiUnavailable(f"GET {url}: HTTP {response.status_code}")
    if response.status_code >= 400:
        raise ApiRequestRejected(f"GET {url}: HTTP {response.status_code} {response.text[:200]}")
    report: dict[str, Any] = response.json()
    return report


def summarize(report: dict[str, Any]) -> DriftSummary:
    features = [f for f in report.get("features", []) if f.get("psi") is not None]
    worst = max(features, key=lambda f: f["psi"], default=None)
    ks_stats = [f["ks_statistic"] for f in features if f.get("ks_statistic") is not None]
    ks_pvalues = [f["ks_pvalue"] for f in features if f.get("ks_pvalue") is not None]
    return DriftSummary(
        api_status=str(report.get("status", "unknown")),
        window_size=int(report.get("window_size", 0)),
        max_psi=float(worst["psi"]) if worst else None,
        max_psi_feature=str(worst["feature"]) if worst else None,
        max_ks_statistic=max(ks_stats, default=None),
        min_ks_pvalue=min(ks_pvalues, default=None),
        features=[
            {k: f.get(k) for k in ("feature", "psi", "ks_statistic", "ks_pvalue", "status")}
            for f in report.get("features", [])
        ],
    )


def shifted(summary: DriftSummary, min_psi: float, ks_alpha: float) -> list[dict[str, Any]]:
    """Statistics with a real shift: KS p-value below ks_alpha (the difference is not chance)
    and PSI of at least min_psi (it is large enough to matter), largest PSI first.

    PSI alone is noisy on a window of a few hundred photos, above all for a statistic with few
    distinct values (megapixels: a handful of camera resolutions); the KS test filters that out.
    """
    found = [
        f
        for f in summary.features
        if f.get("psi") is not None
        and f.get("ks_pvalue") is not None
        and f["psi"] >= min_psi
        and f["ks_pvalue"] < ks_alpha
    ]
    return sorted(found, key=lambda f: f["psi"], reverse=True)


def route_drift(summary: DriftSummary, thresholds: dict[str, Any]) -> Route:
    """Decision of the flow, with the thresholds of params.yaml `drift`."""
    if summary.api_status == "unavailable":
        return "unavailable"  # the API has no reference file: nothing to compare with
    if summary.max_psi is None:
        return "insufficient"  # fewer scanned photos than drift.min_samples
    alpha = float(thresholds["ks_alpha"])
    if shifted(summary, float(thresholds["psi_drift"]), alpha):
        return "drift"
    if shifted(summary, float(thresholds["psi_warning"]), alpha):
        return "warning"
    return "ok"


def markdown_table(summary: DriftSummary, route: Route) -> str:
    def fmt(value: Any) -> str:
        return f"{value:.4f}" if isinstance(value, float) else str(value)

    rows = "\n".join(
        f"| {f['feature']} | {fmt(f['psi'])} | {fmt(f['ks_statistic'])} | "
        f"{fmt(f['ks_pvalue'])} | {f['status']} |"
        for f in summary.features
    )
    return (
        f"## Drift check: **{route}**\n\n"
        f"Window: {summary.window_size} photos; largest PSI {fmt(summary.max_psi)} "
        f"({summary.max_psi_feature}).\n\n"
        "| Statistic | PSI | KS statistic | KS p-value | API status |\n|---|---|---|---|---|\n"
        f"{rows}\n"
    )


@task(name="publish-drift-artifact", retries=1, retry_delay_seconds=5)
def publish_artifact(summary: DriftSummary, route: Route) -> None:
    """Table of the check in the UI's Artifacts tab. Optional: see drift_check_flow."""
    create_markdown_artifact(
        markdown_table(summary, route), key="drift-check", description="PSI and KS per statistic"
    )


@flow(
    name="drift-check",
    description="Reads GET /monitoring/drift, logs PSI and KS, fails on drift (no retraining).",
    on_failure=[write_failure_summary],
)
def drift_check_flow(api_url: str = API_URL) -> dict[str, Any]:
    logger = get_run_logger()
    thresholds = load_params()["drift"]
    summary = summarize(fetch_drift_report(api_url))
    route = route_drift(summary, thresholds)
    logger.info(
        "Drift %s: window %d photos, max PSI %s (%s), max KS %s, min KS p-value %s",
        route,
        summary.window_size,
        summary.max_psi,
        summary.max_psi_feature,
        summary.max_ks_statistic,
        summary.min_ks_pvalue,
    )

    # Optional step: the artifact only helps reading the run. return_state=True keeps its
    # failure inside this flow (logged as a warning) instead of failing the drift check itself.
    state = publish_artifact(summary, route, return_state=True)
    if state.is_failed():
        logger.warning("Drift table not published as an artifact: %s", state.message)

    if route == "drift":
        worst = shifted(summary, float(thresholds["psi_drift"]), float(thresholds["ks_alpha"]))
        names = ", ".join(f"'{f['feature']}' PSI {f['psi']:.3f}" for f in worst)
        raise DriftDetected(
            f"DATA DRIFT on {names}: PSI >= psi_drift {thresholds['psi_drift']} and KS p-value "
            f"< ks_alpha {thresholds['ks_alpha']} (params.yaml). Check the scanned photos, then "
            "start retraining_flow if the models must adapt."
        )
    if route == "warning":
        logger.warning(
            "Moderate shift: PSI >= psi_warning %s with KS p-value < ks_alpha %s",
            thresholds["psi_warning"],
            thresholds["ks_alpha"],
        )
    return {"route": route, **asdict(summary)}


if __name__ == "__main__":
    drift_check_flow()
