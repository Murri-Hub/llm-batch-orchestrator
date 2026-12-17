"""Logging setup: hierarchical loggers, several handlers, distinct formatters, rotation.

Library modules only call ``logging.getLogger(__name__)``; they never configure
anything. Applications (the CLI, a notebook) call :func:`setup_logging` once.

Secrets: the :class:`RedactingFilter` is attached to every *handler* (not to
the logger: logger-level filters are not applied to records coming from child
loggers) so nothing reaches a sink unmasked. It masks API-key-looking strings
and truncates very long messages, which is where a full prompt would hide.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import re
from collections.abc import Mapping
from pathlib import Path

ROOT_LOGGER = "llm_batch_orchestrator"
MAX_MESSAGE_CHARS = 300

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password|authorization)\b(\s*[=:]\s*)\S+"),
)


def redact(message: str) -> str:
    """Mask secrets and truncate long text (pure function)."""
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            message = pattern.sub(r"\1\2***", message)
        else:
            message = pattern.sub("***", message)
    if len(message) > MAX_MESSAGE_CHARS:
        extra = len(message) - MAX_MESSAGE_CHARS
        message = f"{message[:MAX_MESSAGE_CHARS]}...[truncated {extra} chars]"
    return message


class RedactingFilter(logging.Filter):
    """Rewrite each record's message through :func:`redact` (idempotent)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line, easy to ingest into any log pipeline."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "thread": record.threadName,
        }
        if record.exc_info:
            payload["exception"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(
    level: str | int = "INFO",
    log_dir: str | Path | None = None,
    *,
    console: bool = True,
    max_bytes: int = 1_000_000,
    backup_count: int = 3,
    overrides: Mapping[str, str | int] | None = None,
) -> logging.Logger:
    """Configure the ``llm_batch_orchestrator`` logger tree and return its root.

    Handlers: console (short format), rotating text file (detailed format,
    DEBUG) and rotating JSON-lines file (machine readable). Calling it again
    replaces the previous handlers, so it is idempotent.

    ``overrides`` sets levels on sub-trees, e.g.
    ``{"llm_batch_orchestrator.providers": "WARNING"}``.
    """
    root = logging.getLogger(ROOT_LOGGER)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.DEBUG)  # handlers decide what to emit
    root.propagate = False
    redactor = RedactingFilter()

    handlers: list[logging.Handler] = []
    if console:
        stream = logging.StreamHandler()
        stream.setLevel(level)
        stream.setFormatter(logging.Formatter("%(levelname)-7s %(name)s: %(message)s"))
        handlers.append(stream)
    if log_dir is not None:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        text_file = logging.handlers.RotatingFileHandler(
            directory / "orchestrator.log",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        text_file.setLevel(logging.DEBUG)
        text_file.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
        )
        json_file = logging.handlers.RotatingFileHandler(
            directory / "orchestrator.jsonl",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        json_file.setLevel(logging.INFO)
        json_file.setFormatter(JsonFormatter())
        handlers.extend([text_file, json_file])

    for handler in handlers:
        handler.addFilter(redactor)
        root.addHandler(handler)
    if not handlers:
        root.addHandler(logging.NullHandler())
    for name, sub_level in (overrides or {}).items():
        logging.getLogger(name).setLevel(sub_level)
    return root
