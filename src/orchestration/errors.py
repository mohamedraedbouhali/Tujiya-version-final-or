"""Business exceptions of the flows: each names what went wrong and what to do about it.

A bare `RuntimeError` in the Prefect UI says nothing; these classes are what the retry
conditions test (`is_transient`) and what the failure summaries print.
"""

from __future__ import annotations


class OrchestrationError(RuntimeError):
    """Base class of the errors raised by the flows of src/orchestration."""

    #: True when the same call may succeed if tried again a little later (busy lock, service
    #: restarting). The retry conditions of the tasks only retry these.
    transient = False


class CommandFailed(OrchestrationError):
    """An existing command (dvc, python -m src...) exited with a non-zero code."""

    def __init__(self, command: str, returncode: int, tail: str = "") -> None:
        self.command = command
        self.returncode = returncode
        self.tail = tail
        detail = f"\n--- last lines ---\n{tail}" if tail else ""
        super().__init__(f"`{command}` exited with code {returncode}{detail}")


class CommandTimeout(OrchestrationError):
    """An existing command ran past its time budget and was killed."""

    def __init__(self, command: str, seconds: float) -> None:
        self.command = command
        self.seconds = seconds
        super().__init__(f"`{command}` ran longer than {seconds:.0f} s and was stopped")


class DvcLockBusy(CommandFailed):
    """Another `dvc` process holds the repository lock: waiting and retrying is enough."""

    transient = True


class ServiceUnreachable(CommandFailed):
    """A service the command needs (Spark master, MLflow server) cannot be reached: it may be
    down or restarting."""

    transient = True


class ApiUnavailable(OrchestrationError):
    """The Tujya API did not answer (connection refused, timeout or a 5xx)."""

    transient = True


class ApiRequestRejected(OrchestrationError):
    """The Tujya API answered with a 4xx: asking again would get the same answer."""


class DriftDetected(OrchestrationError):
    """The PSI of at least one statistic of the scanned photos reached `drift.psi_drift`."""


class KaggleRunMissing(OrchestrationError):
    """No Kaggle export to import: training runs on Kaggle, not on this machine."""


def is_transient(error: BaseException | None) -> bool:
    """True for the errors worth a retry; a genuine failure is not retried."""
    return bool(getattr(error, "transient", False))
