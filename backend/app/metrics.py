"""Prometheus metrics of the API, served at GET /metrics (docs/monitoring.md).

Two levels, both scraped by the `prometheus` service of docker-compose.yml every 15 s:

- system / API: requests per route and status code, latency histogram per route, requests in
  progress, and the process metrics of the official client (CPU seconds, resident memory,
  open file descriptors, garbage collector);
- model: inference time per task (detection, classification, OCR), top-1 confidence of the
  classifier, scans that ask for a confirmation, off-topic photos refused, chat answers and
  safety refusals, and one gauge per drift statistic (PSI and KS p-value), read from the drift
  monitor (app/drift.py) at each scrape, so the numbers are always those of
  GET /monitoring/drift.

PRIVACY, as everywhere in the project: no health data in a metric name, value or label. So
never the predicted class, a medicine or ingredient name, the photo or the question asked.
Allowed labels: `route` (the route TEMPLATE, never the requested URL), `code` (HTTP status),
`task`, `model` (model name), `version` (Registry or prompt version), plus `statistic` on
the drift gauges, whose only values are the eight image statistics of app/drift.py FEATURES
(brightness, contrast, ...). backend/tests/test_observability.py checks every label.

Each app has its own registry (not the client's global one), so the tests can build many
apps side by side.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from importlib import metadata
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.gc_collector import GCCollector
from prometheus_client.platform_collector import PlatformCollector
from prometheus_client.process_collector import ProcessCollector
from prometheus_client.registry import Collector
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Match
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.drift import FEATURES, RANK, DriftMonitor
from app.logs import REQUEST_ID_HEADER, log, log_prediction, new_request_id, request_id

# Labels a metric may carry (see PRIVACY above); tests/test_observability.py checks them.
ALLOWED_LABELS = frozenset({"route", "code", "task", "model", "version", "statistic"})
UNMATCHED = "unmatched"  # a path no route answers: one label value, whatever the path

# Seconds. An API call takes milliseconds, a chat answer tens of seconds on a 3B model.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
INFERENCE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
# Top-1 probability: finer near the confirmation threshold (0.85).
CONFIDENCE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0)
# GET /monitoring/drift status as a number: -1 no reference, 0 too few photos, then 1-3.
DRIFT_STATUS = {"unavailable": -1, **RANK}


def _ocr_version() -> str:
    try:
        return metadata.version("rapidocr")
    except metadata.PackageNotFoundError:  # pragma: no cover - a backend dependency
        return "unknown"


OCR_MODEL, OCR_VERSION = "rapidocr", _ocr_version()


def model_identity(manifest: dict[str, Any], task: str, default: str) -> tuple[str, str, Any]:
    """Name, Registry version and sha256 of a served model, from models.json."""
    entry = manifest.get(task) or {}
    name = str(entry.get("registered_model") or entry.get("file") or default)
    version = entry.get("version")
    return name, "unknown" if version is None else str(version), entry.get("sha256")


class StateCollector(Collector):
    """Gauges read at scrape time: drift of the scanned photos, models currently loaded."""

    def __init__(
        self,
        drift: Callable[[], DriftMonitor | None],
        manifest: Callable[[], dict[str, Any] | None],
    ) -> None:
        self.drift, self.manifest = drift, manifest

    def describe(self) -> Iterable[Metric]:
        return []  # dynamic families: nothing to check at registration

    def collect(self) -> Iterator[Metric]:
        monitor = self.drift()
        if monitor is not None:
            yield from drift_families(monitor.report())
        manifest = self.manifest()
        info = GaugeMetricFamily(
            "tujya_model_info",
            "Models loaded by the API (1 per served model), with their Registry version.",
            labels=["task", "model", "version"],
        )
        for task, default in (("detect", "detector.onnx"), ("classify", "classifier.onnx")):
            if manifest is not None:
                name, version, _ = model_identity(manifest, task, default)
                info.add_metric([task, name, version], 1)
        yield info


def drift_families(report: dict[str, Any]) -> Iterator[Metric]:
    """The drift report of app/drift.py as gauges: one PSI and one KS p-value per statistic
    (absent while the window has too few photos), the thresholds, the window and the status."""
    psi = GaugeMetricFamily(
        "tujya_drift_psi",
        "Population Stability Index of a photo statistic, window against the reference.",
        labels=["statistic"],
    )
    pvalue = GaugeMetricFamily(
        "tujya_drift_ks_pvalue",
        "Two-sample Kolmogorov-Smirnov p-value of a photo statistic.",
        labels=["statistic"],
    )
    for feature in report.get("features", []):
        if feature["feature"] not in FEATURES:  # pragma: no cover - report built from FEATURES
            continue
        if feature.get("psi") is not None:
            psi.add_metric([feature["feature"]], float(feature["psi"]))
        if feature.get("ks_pvalue") is not None:
            pvalue.add_metric([feature["feature"]], float(feature["ks_pvalue"]))
    yield psi
    yield pvalue
    thresholds = report.get("thresholds", {})
    for name, key, text in (
        ("tujya_drift_psi_drift_threshold", "psi_drift", "PSI from which a shift is a drift."),
        ("tujya_drift_psi_warning_threshold", "psi_warning", "PSI from which it is a warning."),
        ("tujya_drift_ks_alpha", "ks_alpha", "KS p-value under which a shift is real."),
    ):
        if key in thresholds:
            yield GaugeMetricFamily(name, f"{text} (params.yaml drift)", value=thresholds[key])
    yield GaugeMetricFamily(
        "tujya_drift_window_photos",
        "Scanned photos in the drift window.",
        value=report.get("window_size", 0),
    )
    yield GaugeMetricFamily(
        "tujya_drift_photos_seen",
        "Photos added to the drift window since the API started.",
        value=report.get("photos_seen", 0),
    )
    yield GaugeMetricFamily(
        "tujya_drift_status",
        "Drift status: -1 no reference, 0 too few photos, 1 ok, 2 warning, 3 drift.",
        value=DRIFT_STATUS.get(str(report.get("status")), 0),
    )


class Metrics:
    """The metrics of one app, in their own registry."""

    def __init__(
        self,
        api_version: str,
        drift: Callable[[], DriftMonitor | None],
        manifest: Callable[[], dict[str, Any] | None],
    ) -> None:
        self.registry = registry = CollectorRegistry()
        # The client's process metrics: process_cpu_seconds_total, process_resident_memory_bytes,
        # process_open_fds... (Linux /proc: present in the container, absent on Windows).
        ProcessCollector(registry=registry)
        PlatformCollector(registry=registry)
        GCCollector(registry=registry)
        self.requests = Counter(
            "tujya_http_requests",
            "HTTP requests answered, per route template and status code.",
            ["route", "code"],
            registry=registry,
        )
        self.latency = Histogram(
            "tujya_http_request_duration_seconds",
            "Time to answer a request (whole body, streamed answers included).",
            ["route"],
            buckets=LATENCY_BUCKETS,
            registry=registry,
        )
        self.in_progress = Gauge(
            "tujya_http_requests_in_progress",
            "Requests being answered.",
            registry=registry,
        )
        self.inference = Histogram(
            "tujya_inference_seconds",
            "Model time of one photo: detection, classification of all its pills, OCR.",
            ["task", "model", "version"],
            buckets=INFERENCE_BUCKETS,
            registry=registry,
        )
        self.confidence = Histogram(
            "tujya_prediction_confidence",
            "Top-1 probability of the classifier, one observation per pill found.",
            ["task", "model", "version"],
            buckets=CONFIDENCE_BUCKETS,
            registry=registry,
        )
        self.scans = Counter(
            "tujya_scans",
            "Photos run through the models, per route.",
            ["route"],
            registry=registry,
        )
        self.confirmations = Counter(
            "tujya_scan_confirmations",
            "Scans with at least one pill below the confirmation threshold.",
            ["route"],
            registry=registry,
        )
        self.refusals = Counter(
            "tujya_scan_refusals",
            "Photos refused as neither a pill nor a medicine box (off topic).",
            ["route"],
            registry=registry,
        )
        self.chat_answers = Counter(
            "tujya_chat_answers",
            "Answers of the chat agent, per LLM and prompt version.",
            ["model", "version"],
            registry=registry,
        )
        self.chat_refusals = Counter(
            "tujya_chat_safety_refusals",
            "Chat answers refused by the safety step (dose question, no source).",
            ["model", "version"],
            registry=registry,
        )
        build = Gauge("tujya_build_info", "Version of the API.", ["version"], registry=registry)
        build.labels(api_version).set(1)
        registry.register(StateCollector(drift, manifest))

    def start_at_zero(self, scan_routes: Iterable[str], chat_model: str, chat_version: str) -> None:
        """Create the label sets known at start-up with the value 0.

        A counter series that first appears with the value 1 is invisible to `increase()` and
        `rate()` (Prometheus has no earlier sample), so the first scan, confirmation or
        refusal after a start would not be counted on the dashboard.
        """
        for route in scan_routes:
            self.scans.labels(route)
            self.refusals.labels(route)
        self.confirmations.labels("/api/scan")  # only the app asks for a confirmation
        self.chat_answers.labels(chat_model, chat_version)
        self.chat_refusals.labels(chat_model, chat_version)

    def exposition(self) -> Response:
        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)

    # -- model metrics (called by the routers, numbers only) ---------------------------------

    def record_scan(
        self,
        route: str,
        output: Any,
        *,
        confirm_threshold: float,
        confirmation_applies: bool = True,
        refused: bool = False,
        ocr_ms: float | None = None,
    ) -> None:
        """Metrics and "prediction" log lines of one photo run through the models.

        `output` is an app/inference.py ScanOutput: its timings, its detections (their
        confidences only) and the models.json manifest of the served models.
        """
        manifest: dict[str, Any] = output.models or {}
        detections: Sequence[Any] = output.detections
        top1 = [d.probabilities[0] for d in detections if d.probabilities]
        confirm = confirmation_applies and any(p < confirm_threshold for p in top1)
        self.scans.labels(route).inc()
        if confirm:
            self.confirmations.labels(route).inc()
        if refused:
            self.refusals.labels(route).inc()

        det_name, det_version, det_sha = model_identity(manifest, "detect", "detector.onnx")
        self.inference.labels("detect", det_name, det_version).observe(output.detection_ms / 1e3)
        det_conf = [d.confidence for d in detections]
        log_prediction(
            route=route,
            task="detect",
            model=det_name,
            version=det_version,
            sha256=det_sha,
            inference_ms=output.detection_ms,
            pills=len(detections),
            confidence=sum(det_conf) / len(det_conf) if det_conf else None,
        )
        cls_name, cls_version, cls_sha = model_identity(manifest, "classify", "classifier.onnx")
        if detections:  # the classifier runs once per pill found
            labels = ("classify", cls_name, cls_version)
            self.inference.labels(*labels).observe(output.classification_ms / 1e3)
            for probability in top1:
                self.confidence.labels(*labels).observe(probability)
            log_prediction(
                route=route,
                task="classify",
                model=cls_name,
                version=cls_version,
                sha256=cls_sha,
                inference_ms=output.classification_ms,
                pills=len(detections),
                # The lowest top-1 of the photo: the one that decides the confirmation.
                confidence=min(top1) if top1 else None,
                needs_confirmation=confirm if confirmation_applies else None,
            )
        if ocr_ms is not None:
            self.inference.labels("ocr", OCR_MODEL, OCR_VERSION).observe(ocr_ms / 1e3)
            log_prediction(
                route=route,
                task="ocr",
                model=OCR_MODEL,
                version=OCR_VERSION,
                sha256=None,
                inference_ms=ocr_ms,
                pills=len(detections),
                confidence=None,
            )

    def record_chat(self, model: str, version: str, *, refused: bool) -> None:
        self.chat_answers.labels(model, version).inc()
        if refused:
            self.chat_refusals.labels(model, version).inc()


def route_template(scope: Scope) -> str:
    """The template of the route that answered (`/api/medicines/{medicine_id}`), never the
    requested path: bounded label values, and no query string or id in a metric or a log."""
    route = scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    app = scope.get("app")
    for candidate in getattr(app, "routes", []):  # answered before routing (413, 404...)
        match, _ = candidate.matches(scope)
        if match in (Match.FULL, Match.PARTIAL) and isinstance(
            getattr(candidate, "path", None), str
        ):
            return str(candidate.path)
    return UNMATCHED


class ObserveRequests:
    """ASGI middleware: correlation id, request metrics and the "request" log line.

    The id is the client's `X-Request-ID` when it is short and plain, else a new one; it is
    sent back in the response header and is on every log line of the request (app/logs.py).
    Pure ASGI (no BaseHTTPMiddleware), so streamed chat answers are timed to their end.
    """

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app, self.metrics = app, metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = new_request_id(Headers(scope=scope).get(REQUEST_ID_HEADER))
        token = request_id.set(rid)
        code = 500  # an exception that escapes the app becomes a 500 response

        async def send_with_id(message: Message) -> None:
            nonlocal code
            if message["type"] == "http.response.start":
                code = int(message["status"])
                MutableHeaders(scope=message).append("X-Request-ID", rid)
            await send(message)

        started = time.perf_counter()
        self.metrics.in_progress.inc()
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            elapsed = time.perf_counter() - started
            self.metrics.in_progress.dec()
            route = route_template(scope)
            self.metrics.requests.labels(route, str(code)).inc()
            self.metrics.latency.labels(route).observe(elapsed)
            log.info(
                "request",
                extra={
                    "event": "request",
                    "method": scope.get("method", ""),
                    "route": route,
                    "code": code,
                    "duration_ms": round(elapsed * 1000, 1),
                },
            )
            request_id.reset(token)


def metrics_of(request: Request) -> Metrics | None:
    found: Metrics | None = getattr(request.app.state, "metrics", None)
    return found
