"""Shared pieces of the flows: running existing commands, retry rules, cache keys, failure hook.

Prefect orchestrates and schedules; the work itself stays in the existing commands (`dvc repro`,
`python -m src.models...`, the API). Nothing here re-implements a pipeline step.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from src.orchestration.errors import (
    CommandFailed,
    CommandTimeout,
    DvcLockBusy,
    ServiceUnreachable,
    is_transient,
)

ROOT = Path(__file__).resolve().parents[2]  # repository root: dvc and python -m run from here
PARAMS = ROOT / "params.yaml"
# Readable summaries written by the flow-level on_failure hook (logs/ is git-ignored).
FAILURE_DIR = Path(os.environ.get("TUJYA_ORCHESTRATION_LOG_DIR", ROOT / "logs" / "orchestration"))

# Markers, in a failed command's output, of an error that may go away on its own.
LOCK_BUSY = ("unable to acquire lock", "lock is held by", "LockError")
SERVICE_DOWN = (
    "Failed to connect to master",  # Spark master (dvc repro spark_*)
    "Cannot connect to the Docker daemon",
    "Max retries exceeded with url",  # MLflow server (requests)
    "Connection refused",
)


def load_params(path: Path = PARAMS) -> dict[str, Any]:
    """params.yaml, the same file DVC reads (thresholds are never copied into the flows)."""
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def dvc_command() -> list[str]:
    """How to start DVC: `dvc` by default, or TUJYA_DVC (e.g. `uvx --from dvc==3.67.1 dvc`)."""
    return shlex.split(os.environ.get("TUJYA_DVC", "dvc"))


def python_command() -> list[str]:
    """Python of the model commands: this interpreter, or TUJYA_TRAIN_PYTHON (training venv)."""
    return shlex.split(os.environ.get("TUJYA_TRAIN_PYTHON", "")) or [sys.executable]


@dataclass
class CommandResult:
    """What a command did: kept as the task result, so the UI and the cache can show it."""

    command: str
    returncode: int
    seconds: float
    lines: list[str] = field(default_factory=list)

    def tail(self, count: int = 20) -> str:
        return "\n".join(self.lines[-count:])


def classify_failure(command: str, returncode: int, lines: Sequence[str]) -> CommandFailed:
    """The exception matching a failed command: transient (retried) or not."""
    text = "\n".join(lines)
    tail = "\n".join(lines[-20:])
    if any(marker.lower() in text.lower() for marker in LOCK_BUSY):
        return DvcLockBusy(command, returncode, tail)
    if any(marker in text for marker in SERVICE_DOWN):
        return ServiceUnreachable(command, returncode, tail)
    return CommandFailed(command, returncode, tail)


def run_command(
    args: Sequence[str],
    *,
    timeout: float | None = None,
    log: Callable[[str], None] | None = None,
    cwd: Path = ROOT,
) -> CommandResult:
    """Run an existing command from the repository root and stream its output to `log`.

    The time budget is enforced here as well as by the task's `timeout_seconds`: a sync task
    runs in a worker thread, which Prefect cannot interrupt during a blocking call, and it never
    kills a child process. So the command is killed on the same deadline instead of being left
    running in the background.
    """
    command = shlex.join(args)
    lines: list[str] = []
    start = time.monotonic()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen(  # noqa: S603 - fixed command lines of this repository
        list(args),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def pump() -> None:
        assert process.stdout is not None
        for raw in process.stdout:
            line = raw.rstrip()
            lines.append(line)
            if log is not None and line:
                log(line)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        reader.join(timeout=5)
        raise CommandTimeout(command, timeout or 0.0) from None
    reader.join()
    result = CommandResult(command, returncode, round(time.monotonic() - start, 1), lines)
    if returncode != 0:
        raise classify_failure(command, returncode, lines)
    return result


# --- Retry rules -----------------------------------------------------------------------------


def retry_only_transient(task: Any, task_run: Any, state: Any) -> bool:
    """`retry_condition_fn` of the tasks: retry a busy lock or an unreachable service, never a
    real failure (a bug or bad data fails the same way on every attempt and wastes the delay)."""
    error = state.result(raise_on_failure=False)
    return is_transient(error if isinstance(error, BaseException) else None)


# --- Resume: cache keys ----------------------------------------------------------------------


def same_flow_run_key(context: Any, parameters: dict[str, Any]) -> str:
    """`cache_key_fn` of the long steps: one key per (flow run, task, inputs).

    When a flow run is retried (automatically or with Retry in the UI), the steps that already
    succeeded in this run find their key and their stored result, so Prefect does not start their
    process again and the run resumes at the step that failed. A new run has a new key: DVC then
    decides, as always, from the fingerprints in dvc.lock (hashes of the dependencies and
    parameters) whether a stage really has to run again.
    """
    flow_run_id = context.task_run.flow_run_id
    inputs = json.dumps(parameters, sort_keys=True, default=str)
    digest = hashlib.sha256(f"{context.task.task_key}|{inputs}".encode()).hexdigest()[:24]
    # The key names the stored result file: letters, digits and dashes only (Windows paths).
    return f"{flow_run_id}-{digest}"


# --- Flow-level failure hook -----------------------------------------------------------------


def failure_summary(flow_name: str, flow_run: Any, state: Any) -> str:
    """Readable summary of a failed flow run (Markdown): what failed, why, how to resume."""
    error = state.result(raise_on_failure=False)
    reason = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else ""
    parameters = getattr(flow_run, "parameters", {}) or {}
    lines = [
        f"# Flow run failed: {flow_name} / {flow_run.name}",
        "",
        f"- Flow run id: `{flow_run.id}`",
        f"- Finished: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- Attempt: {getattr(flow_run, 'run_count', '?')}",
        f"- State: {state.name} - {state.message or ''}".rstrip(" -"),
        f"- Parameters: `{parameters}`",
        "",
        "## Error",
        "",
        "```",
        reason or "(no exception attached)",
        "```",
        "",
        "## How to resume",
        "",
        "Fix the cause, then press Retry on this flow run in the Prefect UI: the steps that",
        "already succeeded are read from the task cache and are not run again.",
    ]
    return "\n".join(lines) + "\n"


def write_failure_summary(flow: Any, flow_run: Any, state: Any) -> None:
    """`on_failure` hook of every flow: log the summary and keep it in logs/orchestration/.

    A hook must never raise (it would hide the original failure), so any error of its own is
    only printed.
    """
    try:
        text = failure_summary(flow.name, flow_run, state)
        FAILURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = FAILURE_DIR / f"{stamp}-{flow.name}-{flow_run.name}.md"
        path.write_text(text, encoding="utf-8")
        from prefect.logging.loggers import flow_run_logger

        flow_run_logger(flow_run, flow).error("Failure summary written to %s\n%s", path, text)
    except Exception as error:  # pragma: no cover - last resort of a failure hook
        print(f"on_failure hook could not write its summary: {error!r}", file=sys.stderr)
