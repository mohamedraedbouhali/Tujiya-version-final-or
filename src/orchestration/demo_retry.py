"""Flow `demo_retry_flow`: for the demonstration only, it makes failures on purpose.

It does no real work. It exists to show, in the Prefect UI, the error handling used by the real
flows, with failures that are certain to happen instead of waiting for a real outage:

- `flaky-service-call` fails its first `flaky_failures` attempts (a fake 503) and succeeds on a
  task retry: the UI shows the failed attempts, the waits between them, then Completed;
- `expensive-step` is cached per flow run (`cache_key_fn`): when the flow run is retried it is
  shown as Cached and its two seconds of work are not done again;
- `fragile-step` has no retries and fails while the flow run's attempt number is at most
  `failing_attempts`: the flow run is retried once automatically (`retries=1` on the flow); with
  `failing_attempts=2` both attempts fail, the on_failure hook writes its summary, and pressing
  Retry in the UI (attempt 3) completes the run, resuming after the cached step.

Run: `python -m src.orchestration.demo_retry` or the deployment `demo-retry-flow/demo-retry`.
"""

from __future__ import annotations

import time
from datetime import timedelta

from prefect import flow, get_run_logger, task
from prefect.runtime import flow_run, task_run

from src.orchestration.common import same_flow_run_key, write_failure_summary
from src.orchestration.errors import OrchestrationError


class SimulatedOutage(OrchestrationError):
    """A fake temporary error of a service (demo only)."""

    transient = True


class DemoFailure(OrchestrationError):
    """A fake genuine failure that no task retry can fix (demo only)."""


@task(name="expensive-step", cache_key_fn=same_flow_run_key, cache_expiration=timedelta(hours=1))
def expensive_step() -> str:
    get_run_logger().info("Doing the expensive work (2 s); a retried flow run reads the cache")
    time.sleep(2)
    return "expensive result"


@task(name="flaky-service-call", retries=3, retry_delay_seconds=[2, 4, 8])
def flaky_service_call(flaky_failures: int) -> str:
    """Retries with growing delays: 2 s, 4 s, 8 s between the attempts."""
    attempt = task_run.run_count
    if attempt <= flaky_failures:
        raise SimulatedOutage(f"attempt {attempt}: the service answered 503 (simulated)")
    get_run_logger().info("Service answered on attempt %d", attempt)
    return f"answered on attempt {attempt}"


@task(name="fragile-step")
def fragile_step(failing_attempts: int) -> str:
    attempt = flow_run.run_count
    if attempt <= failing_attempts:
        raise DemoFailure(
            f"flow run attempt {attempt} <= failing_attempts={failing_attempts}: failing on "
            "purpose to show the flow retry, the failure hook and the resume"
        )
    return f"succeeded on flow run attempt {attempt}"


@flow(
    name="demo-retry-flow",
    description="Demonstration only: planned failures, task retries, flow retry and resume.",
    retries=1,
    retry_delay_seconds=10,
    on_failure=[write_failure_summary],
)
def demo_retry_flow(flaky_failures: int = 2, failing_attempts: int = 1) -> dict[str, str]:
    cached = expensive_step()
    answer = flaky_service_call(flaky_failures)
    final = fragile_step(failing_attempts)
    return {"expensive": cached, "service": answer, "fragile": final}


if __name__ == "__main__":
    demo_retry_flow()
