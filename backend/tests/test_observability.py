"""GET /metrics, the request id and the JSON logs (app/metrics.py, app/logs.py).

The privacy rule is tested explicitly: after scans of pills whose names, ingredients and
file name are known, none of them appears in a metric, a label or a log line.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app import drift as D
from app.logs import JsonFormatter, TextFormatter, new_request_id
from app.metrics import ALLOWED_LABELS, UNMATCHED
from tests.fake_models import write_models
from tests.test_scan import BOXES, NAMES, photo

# Names the fake pharma tables give the classes of tests/test_scan.py (005 and 007), the
# ingredients, and an upload file name: none may leave the request.
HEALTH_WORDS = ("HYZAAR", "LOSARTAN", "HYDROCHLOROTHIAZIDE", "WARFARIN", "COUMADIN")
FILE_NAME = "warfarin-of-my-mother.png"
# The keys a "prediction" log line may have (app/logs.py PRIVACY).
PREDICTION_KEYS = {
    "timestamp", "level", "logger", "message", "request_id", "event", "route", "task", "model",
    "model_version", "model_sha256", "inference_ms", "pills", "confidence", "needs_confirmation",
}  # fmt: skip
REQUEST_KEYS = {
    "timestamp", "level", "logger", "message", "request_id", "event", "method", "route", "code",
    "duration_ms",
}  # fmt: skip


def samples(client: TestClient) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Every sample of GET /metrics: (name, sorted labels) -> value."""
    response = client.get("/metrics")
    assert response.status_code == 200
    found = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            found[(sample.name, tuple(sorted(sample.labels.items())))] = sample.value
    return found


def value(found: dict, name: str, **labels: str) -> float:
    return found.get((name, tuple(sorted(labels.items()))), 0.0)


def scan(client: TestClient, name: str = FILE_NAME) -> dict:
    response = client.post("/api/scan", files={"image": (name, photo(), "image/png")})
    assert response.status_code == 200, response.text
    return response.json()


# models.json as `python -m src.models.registry publish` writes it (fields used here).
MANIFEST = {
    "detect": {"registered_model": "tujya-pill-detector", "version": 9, "sha256": "a1" * 32},
    "classify": {"registered_model": "tujya-pill-classifier", "version": 8, "sha256": "b2" * 32},
}
DETECT = {"task": "detect", "model": "tujya-pill-detector", "version": "9"}
CLASSIFY = {"task": "classify", "model": "tujya-pill-classifier", "version": "8"}


@pytest.fixture
def models(app: FastAPI) -> Path:
    directory: Path = app.state.settings.models_dir
    write_models(directory, BOXES, NAMES)
    (directory / "models.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    return directory


def json_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    """The captured records of the API loggers, as the JSON lines the container prints."""
    formatter = JsonFormatter()
    return [
        json.loads(formatter.format(record))
        for record in caplog.records
        if record.name.startswith("tujya")
    ]


# --- /metrics ----------------------------------------------------------------------------


def test_metrics_answer_without_sign_in_in_the_prometheus_format(anonymous: TestClient) -> None:
    anonymous.get("/api/health")
    response = anonymous.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    for name in (
        "tujya_http_requests_total",
        "tujya_http_request_duration_seconds_bucket",
        "tujya_http_requests_in_progress",
        "tujya_build_info",
        "tujya_drift_status",
        "python_gc_objects_collected_total",
        "python_info",
    ):
        assert name in text, name
    if sys.platform.startswith("linux"):  # /proc: the container and CI, not a Windows host
        for name in ("process_cpu_seconds_total", "process_resident_memory_bytes"):
            assert name in text, name
        assert "process_open_fds" in text


def test_requests_are_counted_per_route_template_and_code(anonymous: TestClient) -> None:
    anonymous.get("/api/health")
    anonymous.get("/api/health")
    anonymous.get("/api/no-such-page/paracetamol")
    found = samples(anonymous)
    assert value(found, "tujya_http_requests_total", route="/api/health", code="200") == 2
    assert value(found, "tujya_http_requests_total", route=UNMATCHED, code="404") == 1
    assert value(found, "tujya_http_request_duration_seconds_count", route="/api/health") == 2
    # The request being answered (this GET /metrics) is the only one in progress.
    assert value(found, "tujya_http_requests_in_progress") == 1
    assert not any("paracetamol" in str(key) for key in found)


def test_scan_records_inference_confidence_and_model_identity(
    app: FastAPI, user: TestClient, models: Path, pharma: str
) -> None:
    scan(user)
    found = samples(user)
    assert value(found, "tujya_scans_total", route="/api/scan") == 1
    detect, classify = DETECT, CLASSIFY
    assert value(found, "tujya_inference_seconds_count", **detect) == 1
    assert value(found, "tujya_inference_seconds_count", **classify) == 1
    # Two pills found: two top-1 probabilities, both above the 0.85 confirmation threshold.
    assert value(found, "tujya_prediction_confidence_count", **classify) == 2
    assert value(found, "tujya_prediction_confidence_bucket", **classify, le="0.85") == 0
    assert value(found, "tujya_scan_confirmations_total", route="/api/scan") == 0
    assert value(found, "tujya_scan_refusals_total", route="/api/scan") == 0
    # The models are loaded now: their identity is exported (no class, no name).
    assert value(found, "tujya_model_info", **detect) == 1
    assert value(found, "tujya_model_info", **classify) == 1


def test_model_info_waits_for_the_models_to_be_loaded(anonymous: TestClient) -> None:
    found = samples(anonymous)  # a scrape never loads the models
    assert not any(name == "tujya_model_info" for name, _ in found)


def test_scans_that_ask_for_a_confirmation_are_counted(
    app: FastAPI, user: TestClient, models: Path, pharma: str
) -> None:
    app.state.settings = app.state.settings.model_copy(update={"scan_confirm_threshold": 0.9999})
    scan(user)
    scan(user)
    found = samples(user)
    assert value(found, "tujya_scan_confirmations_total", route="/api/scan") == 2
    assert value(found, "tujya_scans_total", route="/api/scan") == 2


def test_off_topic_photos_are_counted_as_refusals(
    app: FastAPI, user: TestClient, pharma: str
) -> None:
    # A faint detection (0.3, under scan_pill_min_confidence 0.5) and no text: refused.
    write_models(app.state.settings.models_dir, [(32.0, 32.0, 12.8, 12.8, 0.3)], NAMES)
    assert scan(user)["kind"] == "unknown"
    found = samples(user)
    assert value(found, "tujya_scan_refusals_total", route="/api/scan") == 1
    # A refused photo asks for no confirmation, whatever its confidence.
    assert value(found, "tujya_scan_confirmations_total", route="/api/scan") == 0


def test_predict_routes_have_their_own_label(
    anonymous: TestClient, models: Path, app: FastAPI
) -> None:
    files = {"image": ("a.png", photo(), "image/png")}
    assert anonymous.post("/predict", files=files).status_code == 200
    assert anonymous.post("/predict/visualize", files=files).status_code == 200
    found = samples(anonymous)
    assert value(found, "tujya_scans_total", route="/predict") == 1
    assert value(found, "tujya_scans_total", route="/predict/visualize") == 1
    assert value(found, "tujya_http_requests_total", route="/predict", code="200") == 1


def test_counters_start_at_zero_so_the_first_event_counts(
    app: FastAPI, anonymous: TestClient
) -> None:
    """A series that appears at 1 is invisible to increase(): the known ones start at 0."""
    found = samples(anonymous)
    for route in ("/api/scan", "/predict", "/predict/visualize"):
        assert ("tujya_scans_total", (("route", route),)) in found
        assert value(found, "tujya_scans_total", route=route) == 0
    assert value(found, "tujya_scan_confirmations_total", route="/api/scan") == 0
    assert ("tujya_scan_confirmations_total", (("route", "/api/scan"),)) in found
    settings = app.state.settings
    chat = {"model": settings.llm_model, "version": settings.llm_prompt_version}
    assert ("tujya_chat_answers_total", tuple(sorted(chat.items()))) in found
    assert ("tujya_chat_safety_refusals_total", tuple(sorted(chat.items()))) in found


def test_the_course_routes_never_count_a_confirmation(
    app: FastAPI, anonymous: TestClient, models: Path
) -> None:
    """/predict returns the top-5 and asks nothing, whatever the threshold."""
    app.state.settings = app.state.settings.model_copy(update={"scan_confirm_threshold": 0.9999})
    files = {"image": ("a.png", photo(), "image/png")}
    assert anonymous.post("/predict", files=files).status_code == 200
    found = samples(anonymous)
    assert value(found, "tujya_scans_total", route="/predict") == 1
    assert ("tujya_scan_confirmations_total", (("route", "/predict"),)) not in found


def test_errors_keep_the_route_template(user: TestClient, models: Path) -> None:
    # The medicine tables are not loaded: the scan answers 503 after routing.
    response = user.post("/api/scan", files={"image": ("a.png", photo(), "image/png")})
    assert response.status_code == 503
    found = samples(user)
    assert value(found, "tujya_http_requests_total", route="/api/scan", code="503") == 1


# --- drift gauges --------------------------------------------------------------------------


def synthetic_reference(n: int = 600) -> D.Reference:
    rng = np.random.default_rng(1)
    values = {name: rng.normal(10, 2, n).tolist() for name in D.FEATURES}
    return D.Reference(values, dict(D.DEFAULT_THRESHOLDS), {"photos": n})


def shifted_rows(n: int, shift: float) -> list[dict[str, float]]:
    rng = np.random.default_rng(2)
    rows = [{name: float(rng.normal(10, 2)) for name in D.FEATURES} for _ in range(n)]
    for row in rows:
        row["brightness"] += shift
    return rows


def test_drift_gauges_follow_the_drift_module(app: FastAPI, anonymous: TestClient) -> None:
    app.state.drift = monitor = D.DriftMonitor(synthetic_reference(), window=100)
    empty = samples(anonymous)
    assert value(empty, "tujya_drift_status") == 0  # too few photos: no PSI, no KS
    assert not any(name == "tujya_drift_psi" for name, _ in empty)

    for row in shifted_rows(100, shift=-6):
        monitor.record(row)
    report = anonymous.get("/monitoring/drift").json()
    found = samples(anonymous)
    assert report["status"] == "drift"
    assert value(found, "tujya_drift_status") == 3
    assert value(found, "tujya_drift_window_photos") == report["window_size"] == 100
    assert value(found, "tujya_drift_photos_seen") == 100
    for feature in report["features"]:
        label = {"statistic": feature["feature"]}
        assert value(found, "tujya_drift_psi", **label) == pytest.approx(feature["psi"])
        assert value(found, "tujya_drift_ks_pvalue", **label) == pytest.approx(
            feature["ks_pvalue"], abs=1e-12
        )
    thresholds = report["thresholds"]
    assert value(found, "tujya_drift_psi_drift_threshold") == thresholds["psi_drift"]
    assert value(found, "tujya_drift_psi_warning_threshold") == thresholds["psi_warning"]
    assert value(found, "tujya_drift_ks_alpha") == thresholds["ks_alpha"]
    # The alert rule of infra/prometheus/rules/tujya.yml, on these numbers: brightness only.
    alerting = {
        f["feature"]
        for f in report["features"]
        if f["psi"] >= thresholds["psi_drift"] and f["ks_pvalue"] < thresholds["ks_alpha"]
    }
    assert alerting == {"brightness"} == set(report["drifted"])

    monitor.reset()
    assert value(samples(anonymous), "tujya_drift_status") == 0


def test_drift_status_without_reference(anonymous: TestClient, app: FastAPI) -> None:
    assert app.state.drift.reference is None
    assert value(samples(anonymous), "tujya_drift_status") == -1


# --- privacy -------------------------------------------------------------------------------


def test_no_health_data_in_metric_labels(
    app: FastAPI, user: TestClient, models: Path, pharma: str
) -> None:
    app.state.drift = D.DriftMonitor(synthetic_reference(), window=100)
    scan(user)
    user.get("/api/pills", params={"q": "warfarin"})
    text = user.get("/metrics").text
    for word in (*HEALTH_WORDS, FILE_NAME, "pills.png"):
        assert word.lower() not in text.lower(), word
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if not sample.name.startswith("tujya_"):
                continue
            assert set(sample.labels) - {"le"} <= ALLOWED_LABELS, sample
            if "statistic" in sample.labels:
                assert sample.labels["statistic"] in D.FEATURES
            if "route" in sample.labels:  # a template, never a query string
                route = sample.labels["route"]
                assert "?" not in route and (route == UNMATCHED or route.startswith("/"))


def test_no_health_data_in_the_logs(
    app: FastAPI, user: TestClient, models: Path, pharma: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="tujya")
    body = scan(user)
    # The answer does hold health data (names of the pills found) ...
    names = {c["name"] for pill in body["pills"] for c in pill["candidates"]}
    assert {"HYZAAR 50MG", "WARFARIN 5MG"} <= names
    user.get("/api/pills", params={"q": "warfarin"})
    # ... and none of it reaches a log line.
    lines = json_lines(caplog)
    assert lines
    printed = "\n".join(json.dumps(line) for line in lines).upper()
    for word in (*HEALTH_WORDS, FILE_NAME.upper()):
        assert word.upper() not in printed, word
    for line in lines:
        assert "class_id" not in line and "question" not in line and "name" not in line
        if line.get("event") == "prediction":
            assert set(line) <= PREDICTION_KEYS, line
        if line.get("event") == "request":
            assert set(line) <= REQUEST_KEYS, line
            assert "?" not in line["route"]


# --- structured logs and the request id ----------------------------------------------------


def test_a_prediction_logs_one_json_line_per_model_with_the_request_id(
    app: FastAPI, user: TestClient, models: Path, pharma: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="tujya")
    response = user.post(
        "/api/scan",
        files={"image": (FILE_NAME, photo(), "image/png")},
        headers={"X-Request-ID": "demo-scan-1"},
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "demo-scan-1"
    lines = [line for line in json_lines(caplog) if line["request_id"] == "demo-scan-1"]
    predictions = {line["task"]: line for line in lines if line.get("event") == "prediction"}
    assert set(predictions) == {"detect", "classify"}  # OCR is off in the tests
    classify = predictions["classify"]
    assert classify["model"] == "tujya-pill-classifier" and classify["model_version"] == "8"
    assert classify["model_sha256"] == "b2" * 6  # the first 12 characters of the sha256
    assert predictions["detect"]["model_sha256"] == "a1" * 6
    assert classify["pills"] == 2 and classify["needs_confirmation"] is False
    assert classify["confidence"] == round(classify["confidence"], 2)
    assert 0 < classify["confidence"] <= 1 and classify["inference_ms"] >= 0
    assert predictions["detect"]["needs_confirmation"] is None
    request = next(line for line in lines if line.get("event") == "request")
    assert request["route"] == "/api/scan" and request["code"] == 200
    assert request["method"] == "POST" and request["duration_ms"] > 0
    for line in lines:
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", line["timestamp"])
        assert line["level"] == "INFO"


def test_every_request_gets_its_own_id(anonymous: TestClient) -> None:
    first = anonymous.get("/api/health").headers["x-request-id"]
    second = anonymous.get("/api/health").headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", first) and first != second
    # An id that is too long or has other characters is replaced, not echoed back.
    sent = anonymous.get("/api/health", headers={"X-Request-ID": "bad id\twith <html>"})
    assert re.fullmatch(r"[0-9a-f]{32}", sent.headers["x-request-id"])
    assert new_request_id("a" * 65) != "a" * 65 and new_request_id("ok-1.2_3") == "ok-1.2_3"


def test_formatters_write_one_json_object_or_a_readable_line() -> None:
    record = logging.makeLogRecord(
        {"name": "tujya.api", "levelname": "INFO", "levelno": 20, "msg": "prediction"}
    )
    record.request_id, record.task = "abc", "detect"
    line = JsonFormatter().format(record)
    assert "\n" not in line
    entry = json.loads(line)
    assert entry["message"] == "prediction" and entry["request_id"] == "abc"
    assert entry["task"] == "detect" and entry["level"] == "INFO"
    text = TextFormatter().format(record)
    assert "[abc] prediction task=detect" in text
