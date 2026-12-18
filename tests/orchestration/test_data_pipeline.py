"""data_pipeline_flow: one `dvc repro` per group, retries of transient errors only, resume."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from src.orchestration import data_pipeline
from src.orchestration.common import CommandResult
from src.orchestration.errors import CommandFailed, DvcLockBusy

ALL_STAGES = [stage for group in data_pipeline.GROUPS for stage in group.stages]


class FakeCommands:
    """Stands in for run_command: records the command lines, fails when `fail` says so."""

    def __init__(self, fail: Callable[[list[str], int], Exception | None] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail

    def __call__(self, args: Sequence[str], **kwargs: Any) -> CommandResult:
        args = list(args)
        self.calls.append(args)
        if self.fail is not None:
            error = self.fail(args, len(self.calls))
            if error is not None:
                raise error
        stages = args[args.index("repro") + 1 :] if "repro" in args else []
        lines = [f"Stage '{s}' didn't change, skipping" for s in stages]
        return CommandResult(" ".join(args), 0, 0.1, lines)

    def repro_calls(self) -> list[list[str]]:
        return [c[c.index("repro") + 1 :] for c in self.calls if "repro" in c]


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    fast = data_pipeline.repro_group.with_options(retry_delay_seconds=0, retry_jitter_factor=None)
    monkeypatch.setattr(data_pipeline, "repro_group", fast)
    monkeypatch.setenv("TUJYA_DVC", "dvc")


def test_each_group_runs_dvc_repro_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCommands()
    monkeypatch.setattr(data_pipeline, "run_command", fake)
    summary = data_pipeline.data_pipeline_flow()
    assert fake.repro_calls() == [list(g.stages) for g in data_pipeline.GROUPS]
    assert fake.calls[-1] == ["dvc", "metrics", "show"]
    assert summary["ran"] == []
    assert sorted(summary["unchanged"]) == sorted(ALL_STAGES)


def test_groups_parameter_selects_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCommands()
    monkeypatch.setattr(data_pipeline, "run_command", fake)
    data_pipeline.data_pipeline_flow(groups=["prepare", "evaluate"])
    assert fake.repro_calls() == [["prepare"], ["evaluate"]]


def test_summarize_reads_what_dvc_ran() -> None:
    result = CommandResult(
        "dvc repro a b",
        0,
        1.0,
        ["Running stage 'a':", "> python -m x", "Stage 'b' didn't change, skipping"],
    )
    found = data_pipeline.summarize("g", result)
    assert (found.ran, found.skipped) == (["a"], ["b"])


def test_a_busy_dvc_lock_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    def busy_twice(args: list[str], n: int) -> Exception | None:
        return DvcLockBusy("dvc repro prepare", 1) if n <= 2 else None

    fake = FakeCommands(busy_twice)
    monkeypatch.setattr(data_pipeline, "run_command", fake)
    data_pipeline.data_pipeline_flow(groups=["prepare"])
    assert fake.repro_calls() == [["prepare"]] * 3


def test_a_genuine_stage_failure_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(args: list[str], n: int) -> Exception | None:
        return CommandFailed("dvc repro prepare", 1, "KeyError: 'label'")

    fake = FakeCommands(broken)
    monkeypatch.setattr(data_pipeline, "run_command", fake)
    state = data_pipeline.data_pipeline_flow(groups=["prepare", "evaluate"], return_state=True)
    assert state.is_failed()
    assert fake.repro_calls() == [["prepare"]]  # one attempt, and the next group never ran


def test_a_retried_run_resumes_at_the_failed_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """The groups that succeeded before the failure come from the task cache on the retry."""
    seen: dict[str, int] = {}

    def export_fails_once(args: list[str], n: int) -> Exception | None:
        if "export_onnx" in args:
            seen["export_onnx"] = seen.get("export_onnx", 0) + 1
            if seen["export_onnx"] == 1:
                return CommandFailed("dvc repro export_onnx", 1, "onnx parity check failed")
        return None

    fake = FakeCommands(export_fails_once)
    monkeypatch.setattr(data_pipeline, "run_command", fake)
    retried = data_pipeline.data_pipeline_flow.with_options(retries=1, retry_delay_seconds=0)
    state = retried(return_state=True)
    assert state.is_completed()
    calls = [c[0] for c in fake.repro_calls()]
    # prepare, spark and prepare_v2 ran once; export_onnx failed then ran again; then evaluate.
    first_try = ["prepare", "spark_index", "prepare_detect_v2", "export_onnx"]
    assert calls == [*first_try, "export_onnx", "evaluate"]


def test_a_failed_metrics_report_does_not_fail_the_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def metrics_broken(args: list[str], n: int) -> Exception | None:
        return CommandFailed("dvc metrics show", 1) if "metrics" in args else None

    monkeypatch.setattr(data_pipeline, "run_command", FakeCommands(metrics_broken))
    state = data_pipeline.data_pipeline_flow(groups=["evaluate"], return_state=True)
    assert state.is_completed()
