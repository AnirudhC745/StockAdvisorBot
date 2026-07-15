import json
import logging

import pytest

from app.intel.core.logging import (
    JsonFormatter,
    bind_engine,
    bind_run,
    configure,
    current_run_id,
    get_logger,
    log_timed,
)


@pytest.fixture
def captured():
    """A platform logger wired to an in-memory capture handler."""

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.DEBUG)
            self.records: list[logging.LogRecord] = []

        def emit(self, record):
            self.records.append(record)

    logger = get_logger("test_capture")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = Capture()
    logger.addHandler(handler)
    yield logger, handler.records
    logger.removeHandler(handler)


def test_run_id_binding(captured):
    logger, records = captured
    logger.info("outside")
    with bind_run("run-42"):
        logger.info("inside")
        assert current_run_id() == "run-42"
        with bind_engine("technical"):
            logger.info("engine scoped")
    logger.info("after")

    assert [r.run_id for r in records] == [None, "run-42", "run-42", None]
    assert [r.engine for r in records] == [None, None, "technical", None]
    assert current_run_id() is None


def test_nested_run_binding_restores(captured):
    logger, records = captured
    with bind_run("outer"):
        with bind_run("inner"):
            logger.info("deep")
        logger.info("shallow")
    assert [r.run_id for r in records] == ["inner", "outer"]


def test_log_timed_accumulates_into_sink(captured):
    logger, records = captured
    sink: dict[str, float] = {}
    with log_timed("engine:technical", sink=sink, logger=logger):
        pass
    first = sink["engine:technical"]
    assert first >= 0.0
    with log_timed("engine:technical", sink=sink):
        pass
    assert sink["engine:technical"] >= first  # accumulates, not overwrites
    assert any(getattr(r, "duration_ms", None) is not None for r in records)


def test_json_formatter_emits_valid_json(captured):
    logger, records = captured
    with bind_run("r1"):
        logger.info("hello %s", "world")
    payload = json.loads(JsonFormatter().format(records[-1]))
    assert payload["message"] == "hello world"
    assert payload["run_id"] == "r1"
    assert payload["level"] == "INFO"
    assert "engine" not in payload  # null context fields omitted


def test_configure_is_idempotent():
    configure()
    configure(json_output=True)
    root = logging.getLogger("intel")
    ours = [h for h in root.handlers if getattr(h, "_intel_handler", False)]
    assert len(ours) == 1
    assert isinstance(ours[0].formatter, JsonFormatter)
    root.removeHandler(ours[0])
