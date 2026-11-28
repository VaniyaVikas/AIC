"""Structured JSON logging with request/workflow context and secret redaction."""

from __future__ import annotations

import contextvars
import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import structlog

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)
workflow_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "workflow_id", default=None
)

_SENSITIVE_KEYS = re.compile(r"(password|secret|token|api_key|authorization)", re.I)
_configured = False


def redact(data: Any) -> Any:
    """Recursively mask values whose key looks sensitive."""
    if isinstance(data, dict):
        return {
            k: "***REDACTED***" if _SENSITIVE_KEYS.search(str(k)) else redact(v)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [redact(v) for v in data]
    return data


def _add_context(_logger: Any, _name: str, event: dict[str, Any]) -> dict[str, Any]:
    if (rid := request_id_var.get()) is not None:
        event["request_id"] = rid
    if (wid := workflow_id_var.get()) is not None:
        event["workflow_id"] = wid
    return event


def _redact_processor(_logger: Any, _name: str, event: dict[str, Any]) -> dict[str, Any]:
    return redact(event)


def configure_logging(level: str = "INFO", log_dir: str | None = None) -> None:
    global _configured
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _add_context,
        _redact_processor,
        structlog.processors.format_exc_info,
    ]
    structlog.configure(
        processors=[*processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(),
        foreign_pre_chain=processors,
    )
    root = logging.getLogger()
    root.handlers.clear()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    root.addHandler(stream)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            Path(log_dir) / "aic.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
        )
        fh.setFormatter(formatter)
        root.addHandler(fh)
    root.setLevel(level.upper())
    logging.captureWarnings(True)
    _configured = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)
