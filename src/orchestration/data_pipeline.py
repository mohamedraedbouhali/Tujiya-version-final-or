"""Flow `data_pipeline_flow`: the DVC pipeline, one task per group of stages.

DVC stays the source of truth: each task runs `dvc repro <stages>` and DVC decides, from the
fingerprints in dvc.lock, which stages really run. Prefect adds the schedule, the retries of
transient errors, the time budgets, the resume of a failed run and the history in the UI.

Run once: `python -m src.orchestration.data_pipeline` (served weekly by src/orchestration/serve.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from prefect import allow_failure, flow, get_run_logger, task
from prefect.tasks import exponential_backoff

from src.orchestration.common import (
    CommandResult,
    dvc_command,
    retry_only_transient,
    run_command,
    same_flow_run_key,
    write_failure_summary,
)


@dataclass(frozen=True)
class StageGroup:
    name: str
    stages: tuple[str, ...]
    timeout_s: int  # time budget of the whole group (the first build of a group is the longest)


# In dvc.yaml order. The frozen training stages (train_detector, train_classifier) are upstream of
# export_onnx but never run: their output is the recorded baseline, training happens on Kaggle.
GROUPS: tuple[StageGroup, ...] = (
    StageGroup("prepare", ("prepare",), 2 * 3600),
    StageGroup(
        "spark",
        (
            "spark_index",
            "spark_quality",
            "spark_split",
            "spark_augment",
            "spark_epillid",
            "spark_rag",
        ),
        4 * 3600,
    ),
    StageGroup("prepare_v2", ("prepare_detect_v2", "prepare_classify_v2"), 3 * 3600),
    StageGroup("export_onnx", ("export_onnx",), 2 * 3600),
    StageGroup("evaluate", ("evaluate",), 2 * 3600),
)

RAN = re.compile(r"Running stage '([^']+)'")
SKIPPED = re.compile(r"Stage '([^']+)' didn't change, skipping")


@dataclass
class StageResult:
    """Result of one group: what DVC ran, what it skipped as unchanged, and the command's end."""

    group: str
    ran: list[str]
    skipped: list[str]
    seconds: float
    tail: str


def summarize(group: str, result: CommandResult) -> StageResult:
    text = "\n".join(result.lines)
    return StageResult(
        group,
        sorted(set(RAN.findall(text))),
        sorted(set(SKIPPED.findall(text))),
        result.seconds,
        result.tail(),
    )


@task(
    name="dvc-repro",
    task_run_name="dvc repro {group}",
    # Retries: only for a busy DVC lock or an unreachable Spark master (retry_only_transient),
    # with a growing delay (30 s, 60 s, 120 s, plus jitter) so a restarting service has time to
    # come back. A real stage failure is not retried: it would fail again the same way.
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=30),
    retry_jitter_factor=0.5,
    retry_condition_fn=retry_only_transient,
    # Resume: a retried flow run reuses the result of the groups that already succeeded
    # (same_flow_run_key) instead of starting `dvc repro` again. DVC would skip their unchanged
    # stages anyway, but only after starting, taking its lock and hashing large image folders.
    cache_key_fn=same_flow_run_key,
    cache_expiration=timedelta(days=2),
    persist_result=True,
)
def repro_group(group: str, stages: list[str], timeout_s: int) -> StageResult:
    """`dvc repro <stages>` for one group; the time budget kills the command when exceeded."""
    logger = get_run_logger()
    result = run_command([*dvc_command(), "repro", *stages], timeout=timeout_s, log=logger.info)
    summary = summarize(group, result)
    logger.info("%s: ran %s, unchanged %s", group, summary.ran or "none", summary.skipped or "none")
    return summary


@task(name="dvc-metrics", timeout_seconds=300)
def metrics_report() -> str:
    """`dvc metrics show`: an extra report for the run's log; optional (see the flow)."""
    logger = get_run_logger()
    result = run_command([*dvc_command(), "metrics", "show"], timeout=280)
    logger.info("DVC metrics:\n%s", result.tail(60))
    return result.tail(60)


@task(name="pipeline-summary")
def pipeline_summary(results: list[StageResult]) -> dict[str, Any]:
    logger = get_run_logger()
    summary = {
        "ran": [stage for r in results for stage in r.ran],
        "unchanged": [stage for r in results for stage in r.skipped],
        "seconds": round(sum(r.seconds for r in results), 1),
    }
    logger.info("Pipeline done: %s", summary)
    return summary


@flow(
    name="data-pipeline",
    description="DVC pipeline: prepare -> spark_* -> prepare_*_v2 -> export_onnx -> evaluate.",
    on_failure=[write_failure_summary],
    log_prints=True,
)
def data_pipeline_flow(groups: list[str] | None = None) -> dict[str, Any]:
    """Run the groups in order (all by default); a failed group stops the run, and Retry on the
    run resumes at that group."""
    chosen = [g for g in GROUPS if groups is None or g.name in groups]
    results: list[StageResult] = []
    for group in chosen:
        # One task per group, each with the time budget of its group.
        task_for_group = repro_group.with_options(timeout_seconds=group.timeout_s + 60)
        results.append(task_for_group(group.name, list(group.stages), group.timeout_s))

    # Optional step: the metrics report is a convenience. allow_failure lets the summary run
    # (and the flow succeed) even when it fails, because the pipeline itself is done and DVC
    # already recorded the metrics files.
    metrics = metrics_report.submit()
    summary = pipeline_summary.submit(
        results, wait_for=[allow_failure(metrics)], return_state=False
    ).result()
    if metrics.state.is_failed():
        get_run_logger().warning("dvc metrics show failed; the pipeline result is unchanged")
    return dict(summary)


if __name__ == "__main__":
    data_pipeline_flow()
