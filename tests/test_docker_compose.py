"""Checks on docker-compose.yml: the Adminer service stays local and pinned."""

import re
from pathlib import Path

import pytest
import yaml

COMPOSE_FILE = Path(__file__).resolve().parents[1] / "docker-compose.yml"


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))["services"]


def test_adminer_service_exists(services: dict) -> None:
    assert "adminer" in services


def test_adminer_port_bound_to_localhost(services: dict) -> None:
    ports = services["adminer"]["ports"]
    assert ports
    for port in ports:
        assert str(port).startswith("127.0.0.1:"), port


def test_adminer_image_pinned(services: dict) -> None:
    image = services["adminer"]["image"]
    name, _, tag = image.partition(":")
    assert name == "adminer"
    assert re.fullmatch(r"\d+\.\d+\.\d+", tag), image


def test_adminer_has_no_password(services: dict) -> None:
    environment = services["adminer"].get("environment", {})
    assert environment.get("ADMINER_DEFAULT_SERVER") == "postgres"
    assert not any("PASSWORD" in key for key in environment)


TOOLS_CONFIG = COMPOSE_FILE.parent / "frontend" / "src" / "lib" / "tools.ts"
TOOL_PORT_VARS = {
    "mlflow": "MLFLOW_PORT",
    "qdrant": "QDRANT_PORT",
    "adminer": "ADMINER_PORT",
    "spark": "SPARK_UI_PORT",
    "prefect": "PREFECT_PORT",
    "grafana": "GRAFANA_PORT",
    "prometheus": "PROMETHEUS_PORT",
    "registry": "REGISTRY_PORT",
}


def test_admin_tools_ports_match_compose_defaults() -> None:
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    tools = TOOLS_CONFIG.read_text(encoding="utf-8")
    for tool, variable in TOOL_PORT_VARS.items():
        default = re.search(rf"\$\{{{variable}:-(\d+)\}}", compose)
        assert default, variable
        assert re.search(rf"^\s*{tool}: {default.group(1)},$", tools, re.M), tool


# --- Prefect (orchestrator, docs/orchestration.md) --------------------------------------------


def test_prefect_image_pinned(services: dict) -> None:
    name, _, tag = services["prefect"]["image"].partition(":")
    assert name == "prefecthq/prefect"
    assert re.fullmatch(r"3\.\d+\.\d+-python3\.\d+", tag), tag


def test_prefect_port_bound_to_localhost(services: dict) -> None:
    assert services["prefect"]["ports"] == ["127.0.0.1:${PREFECT_PORT:-4200}:4200"]


def test_prefect_keeps_its_runs_in_a_named_volume(services: dict) -> None:
    assert "prefect:/root/.prefect" in services["prefect"]["volumes"]
    volumes = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))["volumes"]
    assert "prefect" in volumes
    # Its own SQLite database: the PostgreSQL service is not touched.
    assert "prefect" not in str(services["postgres"])


def test_prefect_has_a_healthcheck_and_restarts(services: dict) -> None:
    service = services["prefect"]
    assert "/api/health" in " ".join(service["healthcheck"]["test"])
    assert service["restart"] == "unless-stopped"


def test_prefect_port_documented_in_env_example() -> None:
    example = (COMPOSE_FILE.parent / ".env.example").read_text(encoding="utf-8")
    assert re.search(r"^# PREFECT_PORT=4200$", example, re.M)
