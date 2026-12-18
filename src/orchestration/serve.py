"""Register the deployments with their schedules and serve them (this process runs the flows).

    $env:PREFECT_API_URL = "http://127.0.0.1:4200/api"     # the `prefect` service of compose
    python -m src.orchestration.serve

The flows run here, on the host, where `dvc`, the data and the venvs are; the `prefect` service
only stores the runs and shows them in its UI. Stop with Ctrl+C: the schedules are paused until
the next start. Schedules use TUJYA_SCHEDULE_TZ (default UTC).
"""

from __future__ import annotations

import os

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule
from prefect.deployments.runner import RunnerDeployment

from src.orchestration.data_pipeline import data_pipeline_flow
from src.orchestration.demo_retry import demo_retry_flow
from src.orchestration.drift_check import drift_check_flow
from src.orchestration.retraining import retraining_flow

TIMEZONE = os.environ.get("TUJYA_SCHEDULE_TZ", "UTC")
# (deployment, cron, what it is for): docs/orchestration.md#schedules
SCHEDULES = {
    "daily-drift": "0 6 * * *",  # every day at 06:00
    "weekly-data": "0 2 * * 0",  # every Sunday at 02:00 (the longest, at night)
}


def deployments() -> list[RunnerDeployment]:
    found = [
        drift_check_flow.to_deployment(
            name="daily-drift",
            schedules=[CronSchedule(cron=SCHEDULES["daily-drift"], timezone=TIMEZONE)],
            tags=["monitoring"],
        ),
        data_pipeline_flow.to_deployment(
            name="weekly-data",
            schedules=[CronSchedule(cron=SCHEDULES["weekly-data"], timezone=TIMEZONE)],
            tags=["dvc"],
        ),
        # Started by a person (after a drift alert or a new Kaggle run), never on a schedule.
        retraining_flow.to_deployment(name="manual-retraining", tags=["models"]),
        demo_retry_flow.to_deployment(name="demo-retry", tags=["demo"]),
    ]
    # to_deployment returns a coroutine only when called from async code; this is sync code.
    return [d for d in found if isinstance(d, RunnerDeployment)]


def main() -> None:
    serve(*deployments())


if __name__ == "__main__":
    main()
