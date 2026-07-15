import dataclasses

import pytest

from app.intel.core.errors import (
    ComputeError,
    ConfigError,
    DataError,
    DataUnavailable,
    FailureRecord,
    IntelError,
    RateLimited,
    RegistryError,
    StaleData,
    StoreError,
)


def test_hierarchy():
    for exc_type in (ConfigError, RegistryError, StoreError, ComputeError, DataError):
        assert issubclass(exc_type, IntelError)
    for exc_type in (DataUnavailable, RateLimited, StaleData):
        assert issubclass(exc_type, DataError)
    # so `except IntelError` at a layer boundary catches everything platform-raised
    assert issubclass(RateLimited, IntelError)


def test_rate_limited_carries_retry_after():
    assert RateLimited().retry_after == 60.0
    assert RateLimited("slow down", retry_after=12.5).retry_after == 12.5


def test_config_error_lists_all_violations():
    err = ConfigError(["a is bad", "b is worse"])
    assert err.violations == ["a is bad", "b is worse"]
    assert "2 problem(s)" in str(err)
    assert "a is bad" in str(err) and "b is worse" in str(err)


def test_failure_record_kind_mapping():
    record = FailureRecord.from_exception(
        "NVDA", "technical", DataUnavailable("no bars"), "2026-07-15T00:00:00")
    assert record.kind == "data_unavailable"
    assert "no bars" in record.detail

    assert FailureRecord.from_exception("A", "e", RateLimited(), "t").kind == "rate_limited"
    assert FailureRecord.from_exception("A", "e", StaleData("old"), "t").kind == "stale_data"
    assert FailureRecord.from_exception("A", "e", ComputeError("boom"), "t").kind == "compute_error"
    # non-platform exceptions degrade to the generic kind but keep the type name
    generic = FailureRecord.from_exception("A", "e", ValueError("bad input"), "t")
    assert generic.kind == "error"
    assert "ValueError" in generic.detail


def test_failure_record_is_frozen():
    record = FailureRecord("A", "e", "error", "d", "t")
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.symbol = "B"  # type: ignore[misc]
