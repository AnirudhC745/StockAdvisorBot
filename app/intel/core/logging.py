"""Structured logging: run-scoped context + timing-as-data.

stdlib-only (ARCHITECTURE.md D11). Two ideas:

  * ContextVars carry run_id/engine, so every record logged anywhere inside a
    `with bind_run(...)` block is attributable to its sweep — including from
    worker threads that inherit the context.
  * `log_timed()` records wall time into a plain dict sink as well as the log
    stream, so SweepReports carry timings as data, not just as log lines.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, MutableMapping

_RUN_ID: ContextVar[str | None] = ContextVar("intel_run_id", default=None)
_ENGINE: ContextVar[str | None] = ContextVar("intel_engine", default=None)

_ROOT_NAME = "intel"


class _ContextFilter(logging.Filter):
    """Stamps run_id/engine from the ambient context onto every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _RUN_ID.get()
        record.engine = _ENGINE.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line; null context fields are omitted."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("run_id", "engine", "duration_ms"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Namespaced platform logger with the context filter installed."""
    full = name if name == _ROOT_NAME or name.startswith(_ROOT_NAME + ".") else f"{_ROOT_NAME}.{name}"
    logger = logging.getLogger(full)
    if not any(isinstance(f, _ContextFilter) for f in logger.filters):
        logger.addFilter(_ContextFilter())
    return logger


def configure(level: int = logging.INFO, json_output: bool = False) -> None:
    """Install a stream handler on the platform root logger. Idempotent —
    reconfiguring replaces the handler rather than stacking duplicates."""
    root = logging.getLogger(_ROOT_NAME)
    root.setLevel(level)
    for handler in [h for h in root.handlers if getattr(h, "_intel_handler", False)]:
        root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler._intel_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(
        JsonFormatter() if json_output
        else logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(handler)


@contextmanager
def bind_run(run_id: str) -> Iterator[None]:
    token = _RUN_ID.set(run_id)
    try:
        yield
    finally:
        _RUN_ID.reset(token)


@contextmanager
def bind_engine(engine_key: str) -> Iterator[None]:
    token = _ENGINE.set(engine_key)
    try:
        yield
    finally:
        _ENGINE.reset(token)


def current_run_id() -> str | None:
    return _RUN_ID.get()


@contextmanager
def log_timed(
    label: str,
    sink: MutableMapping[str, float] | None = None,
    logger: logging.Logger | None = None,
    level: int = logging.DEBUG,
) -> Iterator[None]:
    """Time a block. Accumulates (label -> seconds) into `sink` so repeated
    blocks under one label sum, and optionally logs with duration_ms."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if sink is not None:
            sink[label] = sink.get(label, 0.0) + elapsed
        if logger is not None:
            logger.log(level, "%s took %.3fs", label, elapsed,
                       extra={"duration_ms": round(elapsed * 1000, 3)})
