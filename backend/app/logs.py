"""Structured logs of the API: one JSON object per line on standard output (no log file).

Every record carries a timestamp, a level, the logger, a message and the correlation id of
the request it belongs to (`request_id`, also returned in the `X-Request-ID` header), so all
the lines of one request can be found together (`docker compose logs backend | grep <id>`).
The access line of each request ("request") gives its route, method, status code and
duration; a prediction adds one "prediction" line per model (see `log_prediction`).

PRIVACY, same rule as the metrics (app/metrics.py) and the activity log (app/activity.py):
a log line NEVER holds health data, so never the predicted class, a medicine or ingredient
name, the photo or any of its bytes, the file name, the question asked to the chat or its
answer. Routes are logged as their template (`/api/medicines/{medicine_id}`), never as the
requested URL, whose query string can hold a medicine name (`?q=...`). Allowed in a
prediction line: task, model name, Registry version, abbreviated sha256, inference time,
number of pills found, a rounded confidence and whether a confirmation is asked.
backend/tests/test_observability.py checks it.

Who does what: these logs are for operating the service (they go to Docker's log driver
and disappear with the container); the `activity_events` table (app/activity.py) is the
audit trail of the admin pages (who did what and when, kept `activity_retention_days`).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Literal

LogFormat = Literal["json", "text"]

# The correlation id of the request being served ("-" outside a request).
request_id: ContextVar[str] = ContextVar("request_id", default="-")
# A client may send its own id (the frontend, a load test): kept when it is short and plain.
_CLIENT_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
REQUEST_ID_HEADER = "x-request-id"

# Names of the API loggers that get the handler; uvicorn's access log is replaced by the
# "request" line of app/metrics.py, which has the route template and the request id.
LOGGERS = ("tujya", "uvicorn.error")
_HANDLER_FLAG = "_tujya_handler"
# Standard attributes of a LogRecord: everything else passed in `extra` is a field.
_RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}

log = logging.getLogger("tujya.api")


def new_request_id(sent: str | None = None) -> str:
    """The client's id when it is acceptable, else a new random one (32 hex characters)."""
    if sent and _CLIENT_ID.fullmatch(sent):
        return sent
    return uuid.uuid4().hex


class RequestIdFilter(logging.Filter):
    """Adds `request_id` to every record (the id of the request this code runs for)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id.get()
        return True


def fields(record: logging.LogRecord) -> dict[str, Any]:
    """The extra fields of a record (the `extra=` of the logging call)."""
    return {k: v for k, v in vars(record).items() if k not in _RESERVED and k != "request_id"}


class JsonFormatter(logging.Formatter):
    """One JSON object per record: timestamp (UTC, ISO 8601), level, logger, message,
    request_id, then the extra fields of the call."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id.get()),
            **fields(record),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    """Readable lines for development: time, level, request id, message, then key=value."""

    def format(self, record: logging.LogRecord) -> str:
        extra = " ".join(f"{k}={v}" for k, v in fields(record).items())
        line = (
            f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} "
            f"[{getattr(record, 'request_id', '-')}] {record.getMessage()}"
        )
        line = f"{line} {extra}" if extra else line
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def configure_logging(level: str = "INFO", fmt: LogFormat = "json") -> logging.Handler:
    """Send the API loggers to standard output, in JSON (default) or text.

    Idempotent: a new call (tests build one app each) replaces the handler of the previous
    one and leaves any other handler alone. The access log of uvicorn is turned off: the
    "request" line of app/metrics.py replaces it.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(RequestIdFilter())
    setattr(handler, _HANDLER_FLAG, True)
    for name in LOGGERS:
        logger = logging.getLogger(name)
        for old in [h for h in logger.handlers if getattr(h, _HANDLER_FLAG, False)]:
            logger.removeHandler(old)
        logger.addHandler(handler)
        logger.setLevel(level.upper())
    # uvicorn's start-up and error lines: here only, not again through uvicorn's own handler.
    # "tujya" keeps propagating: the root logger has no handler under uvicorn, and the tests'
    # log capture listens there.
    logging.getLogger("uvicorn.error").propagate = False
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False
    access.disabled = True
    return handler


def short_sha(digest: object) -> str | None:
    """The first 12 hex characters of a sha256, enough to tell two model files apart."""
    return str(digest)[:12] if digest else None


def log_prediction(
    *,
    route: str,
    task: str,
    model: str,
    version: object,
    sha256: object,
    inference_ms: float,
    pills: int,
    confidence: float | None,
    needs_confirmation: bool | None = None,
) -> None:
    """One "prediction" line per model run. Numbers and model identity only (PRIVACY above)."""
    log.info(
        "prediction",
        extra={
            "event": "prediction",
            "route": route,
            "task": task,
            "model": model,
            "model_version": None if version is None else str(version),
            "model_sha256": short_sha(sha256),
            "inference_ms": round(inference_ms, 1),
            "pills": pills,
            "confidence": None if confidence is None else round(confidence, 2),
            "needs_confirmation": needs_confirmation,
        },
    )
