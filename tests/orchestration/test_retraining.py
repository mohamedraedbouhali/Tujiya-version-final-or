"""retraining_flow: stops cleanly without a Kaggle run, publishes nothing without a gain."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.orchestration import data_pipeline, drift_check, retraining
from src.orchestration.common import CommandResult


def import_output(*results: dict[str, Any]) -> list[str]:
    """What `python -m src.models.<...>.import_kaggle` prints: the order, then one JSON each."""
    text = "import order: a.zip, b.zip\n" + "\n".join(json.dumps(r, indent=2) for r in results)
    return text.splitlines()


NOT_PROMOTED = {
    "arch": "yolo11s",
    "version": 7,
    "alias": "challenger",
    "promoted": False,
    "promotion": "not promoted: gain +0.0010 < 0.005; challenger",
}
PROMOTED = {
    "arch": "yolo11m",
    "version": 8,
    "alias": "champion",
    "promoted": True,
    "promotion": "promoted: gain +0.0200 >= 0.005",
}


class FakeCommands:
    def __init__(self, import_lines: list[str] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.import_lines = import_lines or []

    def __call__(self, args: Sequence[str], **kwargs: Any) -> CommandResult:
        args = list(args)
        self.calls.append(args)
        lines = self.import_lines if any(a.endswith(".import_kaggle") for a in args) else []
        return CommandResult(" ".join(args), 0, 0.1, lines)

    def modules(self) -> list[str]:
        return [c[c.index("-m") + 1] if "-m" in c else c[1] for c in self.calls]


@pytest.fixture
def commands(monkeypatch: pytest.MonkeyPatch) -> FakeCommands:
    fake = FakeCommands()
    monkeypatch.setattr(retraining, "run_command", fake)
    monkeypatch.setattr(data_pipeline, "run_command", fake)
    monkeypatch.setenv("TUJYA_DVC", "dvc")
    # The API is stopped: the optional drift check fails at once (no retry wait) and the flow
    # goes on.
    monkeypatch.setattr(
        retraining,
        "fetch_drift_report",
        drift_check.fetch_drift_report.with_options(retries=0),
    )

    def api_down(url: str) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(drift_check, "http_get", api_down)
    return fake


@pytest.fixture
def exports_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(retraining, "EXPORTS_DIR", tmp_path / "kaggle_exports")
    return tmp_path / "kaggle_exports"


def test_without_a_kaggle_run_the_flow_stops_cleanly(
    commands: FakeCommands, exports_dir: Path
) -> None:
    state = retraining.retraining_flow(model="detector", return_state=True)
    assert state.is_completed()  # not a failure: training waits for Kaggle
    assert "Kaggle" in (state.message or "")
    assert "package_kaggle" in (state.message or "")
    assert commands.modules() == ["repro"]  # the datasets only: no import, no publication


def test_no_promotion_without_gain_means_no_publication(
    commands: FakeCommands, exports_dir: Path, tmp_path: Path
) -> None:
    export = tmp_path / "detector-yolo11s.zip"
    export.write_bytes(b"zip")
    commands.import_lines = import_output(NOT_PROMOTED)
    state = retraining.retraining_flow(exports=[str(export)], return_state=True)
    assert state.is_completed()
    assert "nothing promoted" in (state.message or "")
    modules = commands.modules()
    assert "src.models.detection.import_kaggle" in modules
    assert "src.models.registry" not in modules  # nothing published


def test_a_promoted_champion_is_published(
    commands: FakeCommands, exports_dir: Path, tmp_path: Path
) -> None:
    export = tmp_path / "classifier-convnext.zip"
    export.write_bytes(b"zip")
    commands.import_lines = import_output(NOT_PROMOTED, PROMOTED)
    result = retraining.retraining_flow(model="classifier", exports=[str(export)])
    assert result["published"] is True
    publish = [c for c in commands.calls if "src.models.registry" in c]
    assert publish and publish[0][-1] == "publish"
    assert "src.models.classification.import_kaggle" in commands.modules()


def test_exports_waiting_in_the_folder_are_imported_then_archived(
    commands: FakeCommands, exports_dir: Path
) -> None:
    folder = exports_dir / "detector"
    folder.mkdir(parents=True)
    (folder / "run-1.zip").write_bytes(b"zip")
    commands.import_lines = import_output(NOT_PROMOTED)
    retraining.retraining_flow(model="detector")
    assert not (folder / "run-1.zip").exists()
    assert (folder / "imported" / "run-1.zip").exists()


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([], False),
        ([NOT_PROMOTED], False),
        ([{**PROMOTED, "alias": "challenger"}], False),
        ([NOT_PROMOTED, PROMOTED], True),
    ],
)
def test_should_publish_only_on_a_new_champion(
    results: list[dict[str, Any]], expected: bool
) -> None:
    assert retraining.should_publish(results) is expected


def test_parse_import_output_reads_every_result() -> None:
    parsed = retraining.parse_import_output(import_output(NOT_PROMOTED, PROMOTED))
    assert [r["version"] for r in parsed] == [7, 8]
    assert retraining.parse_import_output(["nothing printed"]) == []
