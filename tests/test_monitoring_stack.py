"""The monitoring and delivery stack (docs/monitoring.md, docs/delivery.md).

docker-compose.yml services, the Prometheus configuration and alert rules, the Grafana
provisioning, and the dev / staging / prod overlays. Every metric that a rule or a dashboard
panel uses must be one the API really exports: a renamed metric fails here, not silently
in Grafana. The tests that need Docker (`docker compose config`, promtool) are skipped
without it.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import drift as D

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yml"
PROMETHEUS = ROOT / "infra" / "prometheus"
GRAFANA = ROOT / "infra" / "grafana"
OVERLAYS = ROOT / "infra" / "compose"
DOCKER = shutil.which("docker")
needs_docker = pytest.mark.skipif(DOCKER is None, reason="Docker is not installed")


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def services(compose: dict) -> dict:
    return compose["services"]


# --- docker-compose.yml ----------------------------------------------------------------------

PINNED = {
    "prometheus": r"prom/prometheus:v3\.\d+\.\d+",
    "grafana": r"grafana/grafana:\d+\.\d+\.\d+",
    "registry": r"registry:2\.\d+\.\d+",
}
PORTS = {"prometheus": 9090, "grafana": 3000, "registry": 5001}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_monitoring_images_are_official_and_pinned(services: dict, name: str) -> None:
    assert re.fullmatch(PINNED[name], services[name]["image"]), services[name]["image"]


@pytest.mark.parametrize("name", sorted(PORTS))
def test_monitoring_ports_are_local_only(services: dict, name: str) -> None:
    (port,) = services[name]["ports"]
    assert port.startswith("127.0.0.1:"), port
    default = re.search(r"\$\{\w+_PORT:-(\d+)\}", port)
    assert default and int(default.group(1)) == PORTS[name]


def test_host_ports_never_clash(services: dict) -> None:
    """Each published default port belongs to one service (8080 web, 8000 API, ...)."""
    owners: dict[str, str] = {}
    for name, service in services.items():
        for port in service.get("ports", []):
            host = re.sub(r"\$\{\w+:-(\d+)\}", r"\1", str(port)).split(":")[1]
            assert host not in owners, f"{name} and {owners[host]} both publish {host}"
            owners[host] = name


@pytest.mark.parametrize("name", sorted(PORTS))
def test_monitoring_services_keep_their_data_in_named_volumes(compose: dict, name: str) -> None:
    mounts = compose["services"][name]["volumes"]
    data = {"prometheus": "/prometheus", "grafana": "/var/lib/grafana",
            "registry": "/var/lib/registry"}[name]  # fmt: skip
    assert f"{name}:{data}" in mounts
    assert name in compose["volumes"]


@pytest.mark.parametrize("name", sorted(PORTS))
def test_monitoring_services_have_a_healthcheck(services: dict, name: str) -> None:
    service = services[name]
    assert service["healthcheck"]["test"][0] == "CMD"
    assert service["restart"] == "unless-stopped"


def test_configuration_is_versioned_and_mounted_read_only(services: dict) -> None:
    assert "./infra/prometheus:/etc/prometheus:ro" in services["prometheus"]["volumes"]
    grafana = services["grafana"]["volumes"]
    assert "./infra/grafana/provisioning:/etc/grafana/provisioning:ro" in grafana
    assert "./infra/grafana/dashboards:/etc/grafana/dashboards:ro" in grafana


def test_grafana_is_read_only_for_anonymous_visitors(services: dict) -> None:
    env = services["grafana"]["environment"]
    assert env["GF_AUTH_ANONYMOUS_ENABLED"] == "true"
    assert env["GF_AUTH_ANONYMOUS_ORG_ROLE"] == "Viewer"
    assert env["GF_USERS_ALLOW_SIGN_UP"] == "false"
    assert env["GF_ANALYTICS_REPORTING_ENABLED"] == "false"


def test_the_backend_logs_json_by_default(services: dict) -> None:
    for name in ("backend", "pharma-init", "rag-init"):
        env = services[name]["environment"]
        assert env["TUJYA_LOG_FORMAT"] == "json" and env["TUJYA_LOG_LEVEL"] == "INFO"


def test_new_ports_are_documented_in_env_example() -> None:
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for line in ("# PROMETHEUS_PORT=9090", "# GRAFANA_PORT=3000", "# REGISTRY_PORT=5001"):
        assert re.search(rf"^{re.escape(line)}$", example, re.M), line


def test_nginx_does_not_forward_metrics() -> None:
    """/metrics is only on the private network and 127.0.0.1:8000, not on the web site."""
    nginx = (ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    assert "/metrics" not in nginx


# --- Prometheus --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def prometheus() -> dict:
    return yaml.safe_load((PROMETHEUS / "prometheus.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rules() -> dict[str, dict]:
    groups = yaml.safe_load((PROMETHEUS / "rules" / "tujya.yml").read_text(encoding="utf-8"))
    return {rule["alert"]: rule for group in groups["groups"] for rule in group["rules"]}


def test_prometheus_scrapes_the_api_every_15_seconds(prometheus: dict) -> None:
    assert prometheus["global"]["scrape_interval"] == "15s"
    jobs = {job["job_name"]: job for job in prometheus["scrape_configs"]}
    backend = jobs["backend"]
    assert backend["metrics_path"] == "/metrics"
    assert backend["static_configs"][0]["targets"] == ["backend:8000"]
    assert prometheus["rule_files"] == ["/etc/prometheus/rules/*.yml"]


def test_drift_alert_uses_psi_and_ks_for_five_minutes(rules: dict) -> None:
    alert = rules["DataDriftDetected"]
    assert alert["for"] == "5m"
    expr = alert["expr"]
    for name in ("tujya_drift_psi", "tujya_drift_psi_drift_threshold", "tujya_drift_ks_pvalue",
                 "tujya_drift_ks_alpha"):  # fmt: skip
        assert re.search(rf"\b{name}\b", expr), name
    # The thresholds come from the API (params.yaml through the reference), never typed here.
    assert not re.search(r"\b0\.(25|1|01)\b", expr)


def test_backend_down_alert(rules: dict) -> None:
    alert = rules["BackendDown"]
    assert alert["expr"].strip() == 'up{job="backend"} == 0' and alert["for"] == "1m"


def test_drift_thresholds_exported_by_the_api_are_those_of_params_yaml() -> None:
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["drift"]
    for key in ("psi_drift", "psi_warning", "ks_alpha"):
        assert D.DEFAULT_THRESHOLDS[key] == params[key], key
    reference = ROOT / "data" / "processed" / "c3pi" / "drift" / "reference.json"
    if reference.is_file():  # DVC output: on the dev machine, not in CI
        thresholds = D.Reference.load(reference).thresholds
        for key in ("psi_drift", "psi_warning", "ks_alpha"):
            assert thresholds[key] == params[key], key


# --- every metric used by a rule or a panel exists -----------------------------------------------


def exported_metrics(app: FastAPI) -> set[str]:
    """Names of the metric families of GET /metrics, with a reference, models and traffic."""
    import cv2
    import numpy as np
    from prometheus_client.parser import text_string_to_metric_families

    from backend.tests.fake_models import write_models

    rng = np.random.default_rng(0)
    values = {name: rng.normal(10, 2, 300).tolist() for name in D.FEATURES}
    app.state.drift = monitor = D.DriftMonitor(D.Reference(values, dict(D.DEFAULT_THRESHOLDS), {}))
    for _ in range(40):
        monitor.record({name: float(rng.normal(10, 2)) for name in D.FEATURES})
    # One red pill on a white photo, found by a fake detector (backend/tests/fake_models.py).
    names = ["005", "007", "009", "011", "013", "015"]
    write_models(app.state.settings.models_dir, [(32.0, 32.0, 16.0, 16.0, 0.9)], names)
    picture = np.full((64, 64, 3), 255, dtype=np.uint8)
    picture[24:40, 24:40] = (0, 0, 255)
    png = cv2.imencode(".png", picture)[1].tobytes()
    client = TestClient(app)
    assert client.post("/predict", files={"image": ("a.png", png, "image/png")}).is_success
    names = set()
    for family in text_string_to_metric_families(client.get("/metrics").text):
        names |= {sample.name for sample in family.samples} | {family.name}
    # Counters registered but not yet incremented in this test (no chat, no confirmation).
    names |= {"tujya_scan_confirmations_total", "tujya_scan_refusals_total",
              "tujya_chat_answers_total", "tujya_chat_safety_refusals_total"}  # fmt: skip
    # Process metrics come from /proc: in the container and CI, not on a Windows host.
    names |= {"process_cpu_seconds_total", "process_resident_memory_bytes", "process_open_fds"}
    return names


def used_metrics(expression: str) -> set[str]:
    """Metric names of a PromQL expression (functions, labels and keywords removed)."""
    without_labels = re.sub(r"\{[^}]*\}", "", expression)
    without_ranges = re.sub(r"\[[^\]]*\]", "", without_labels)
    keywords = {"sum", "max", "min", "count", "rate", "increase", "by", "on", "and", "or",
                "group_left", "histogram_quantile", "clamp_min", "vector", "le", "route",
                "task", "model", "version", "statistic", "job", "instance", "code"}  # fmt: skip
    words = set(re.findall(r"\b[a-zA-Z_:][a-zA-Z0-9_:]*\b", without_ranges)) - keywords
    return {w for w in words if "_" in w}


def dashboard_expressions() -> list[str]:
    board = json.loads((GRAFANA / "dashboards" / "tujya.json").read_text(encoding="utf-8"))
    return [t["expr"] for panel in board["panels"] for t in panel.get("targets", [])]


def test_rules_and_panels_only_use_metrics_the_api_exports(app: FastAPI) -> None:
    exported = exported_metrics(app)
    from_prometheus = {"up", "ALERTS"}  # series made by Prometheus itself
    rules = yaml.safe_load((PROMETHEUS / "rules" / "tujya.yml").read_text(encoding="utf-8"))
    expressions = [r["expr"] for g in rules["groups"] for r in g["rules"]]
    expressions += dashboard_expressions()
    for expression in expressions:
        missing = used_metrics(expression) - exported - from_prometheus
        assert not missing, (expression, missing)


# --- Grafana -----------------------------------------------------------------------------------


def test_grafana_datasource_and_dashboard_are_provisioned() -> None:
    datasource = yaml.safe_load(
        (GRAFANA / "provisioning" / "datasources" / "prometheus.yml").read_text("utf-8")
    )["datasources"][0]
    assert datasource["uid"] == "prometheus" and datasource["url"] == "http://prometheus:9090"
    provider = yaml.safe_load(
        (GRAFANA / "provisioning" / "dashboards" / "tujya.yml").read_text("utf-8")
    )["providers"][0]
    assert provider["options"]["path"] == "/etc/grafana/dashboards"
    assert provider["allowUiUpdates"] is False


def test_the_tujya_dashboard_has_the_expected_rows() -> None:
    board = json.loads((GRAFANA / "dashboards" / "tujya.json").read_text(encoding="utf-8"))
    assert board["uid"] == "tujya" and board["title"] == "Tujya"
    rows = [p["title"] for p in board["panels"] if p["type"] == "row"]
    assert rows == [
        "Service health",
        "API traffic and errors",
        "API latency",
        "API process resources",
        "Model inference",
        "Confidence and confirmations",
        "Data drift of the scanned photos",
    ]
    for panel in board["panels"]:
        if panel["type"] != "row":
            assert panel["datasource"]["uid"] == "prometheus", panel["title"]
    expressions = " ".join(dashboard_expressions())
    for needed in ("histogram_quantile(0.5", "histogram_quantile(0.95",
                   "tujya_drift_psi_drift_threshold", 'up{job="backend"}'):  # fmt: skip
        assert needed in expressions, needed


# --- dev / staging / prod overlays -----------------------------------------------------------


def compose_config(*overlays: str, **env: str) -> subprocess.CompletedProcess[str]:
    """`docker compose config` of the base file and overlays, with .env.example (never .env)."""
    files = ["-f", str(COMPOSE)]
    for overlay in overlays:
        files += ["-f", str(OVERLAYS / f"docker-compose.{overlay}.yml")]
    assert DOCKER
    return subprocess.run(  # noqa: S603 (fixed docker command)
        [DOCKER, "compose", "--env-file", str(ROOT / ".env.example"), *files,
         "config", "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
        env={**__import__("os").environ, **env},
    )  # fmt: skip


RELEASE_ENV = {
    "TUJYA_VERSION": "v6.3.0-monitoring",
    "TUJYA_ADMIN_PASSWORD": "a-long-test-password",
    "GRAFANA_ADMIN_PASSWORD": "another-test-password",
}


@needs_docker
def test_base_compose_file_is_valid() -> None:
    done = compose_config()
    assert done.returncode == 0, done.stderr
    assert {"prometheus", "grafana", "registry"} <= set(json.loads(done.stdout)["services"])


@needs_docker
def test_dev_overlay_builds_locally_with_text_logs() -> None:
    done = compose_config("dev")
    assert done.returncode == 0, done.stderr
    services = json.loads(done.stdout)["services"]
    backend = services["backend"]
    assert "build" in backend and backend["pull_policy"] == "build"
    assert backend["environment"]["TUJYA_LOG_FORMAT"] == "text"
    assert backend["environment"]["TUJYA_LOG_LEVEL"] == "DEBUG"
    assert "TUJYA_DATABASE_URL" in backend["environment"]  # merged, not replaced
    assert "adminer" in services


@needs_docker
@pytest.mark.parametrize("environment", ["staging", "prod"])
def test_release_overlays_pull_versioned_images(environment: str) -> None:
    done = compose_config(environment, **RELEASE_ENV)
    assert done.returncode == 0, done.stderr
    services = json.loads(done.stdout)["services"]
    for name in ("backend", "pharma-init", "rag-init"):
        assert services[name]["image"] == "localhost:5001/tujya-backend:v6.3.0-monitoring"
        assert "build" not in services[name]
        assert services[name]["environment"]["TUJYA_LOG_FORMAT"] == "json"
    assert services["frontend"]["image"] == "localhost:5001/tujya-frontend:v6.3.0-monitoring"
    assert "build" not in services["frontend"]
    for name in ("backend", "frontend", "postgres", "prometheus", "grafana", "registry"):
        assert services[name]["restart"] == "always", name
    assert "adminer" not in services  # only with --profile debug


@needs_docker
def test_prod_has_no_demo_account_and_no_anonymous_grafana() -> None:
    services = json.loads(compose_config("prod", **RELEASE_ENV).stdout)["services"]
    assert services["backend"]["environment"]["TUJYA_SEED_DEMO_USER"] == "false"
    assert services["grafana"]["environment"]["GF_AUTH_ANONYMOUS_ENABLED"] == "false"
    assert "--storage.tsdb.retention.time=30d" in services["prometheus"]["command"]


@needs_docker
@pytest.mark.parametrize("environment", ["staging", "prod"])
def test_release_overlays_refuse_to_run_without_a_version(environment: str) -> None:
    done = compose_config(environment, **{**RELEASE_ENV, "TUJYA_VERSION": ""})
    assert done.returncode != 0 and "TUJYA_VERSION" in done.stderr


@needs_docker
def test_prod_requires_the_passwords() -> None:
    done = compose_config("prod", TUJYA_VERSION="v1")
    assert done.returncode != 0
    assert "TUJYA_ADMIN_PASSWORD" in done.stderr or "GRAFANA_ADMIN_PASSWORD" in done.stderr


# --- promtool: the alert rules fire as documented ------------------------------------------------


@needs_docker
def test_alert_rules_pass_their_promtool_unit_tests(services: dict) -> None:
    image = services["prometheus"]["image"]
    done = subprocess.run(  # noqa: S603 (fixed docker command)
        [DOCKER or "docker", "run", "--rm", "-v", f"{PROMETHEUS.as_posix()}:/etc/prometheus:ro",
         "--entrypoint", "promtool", image, "test", "rules",
         "/etc/prometheus/tests/tujya_test.yml"],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )  # fmt: skip
    if done.returncode != 0 and "Cannot connect to the Docker daemon" in done.stderr:
        pytest.skip("Docker is installed but not running")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SUCCESS" in done.stdout + done.stderr
