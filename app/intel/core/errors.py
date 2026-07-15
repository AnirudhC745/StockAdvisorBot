"""Typed error hierarchy + FailureRecord.

House rule (ARCHITECTURE.md D9): failures are data. Exceptions stay within
their layer; what crosses layer boundaries is a FailureRecord riding in a
FeatureFrame or SweepReport. A sweep never aborts because one symbol or one
engine failed.

This module is stdlib-only by design so any layer may import it freely.
"""

from __future__ import annotations

from dataclasses import dataclass


class IntelError(Exception):
    """Base for every platform error."""


class ConfigError(IntelError):
    """Invalid configuration. Carries ALL violations found, not just the
    first, so one load attempt yields one complete fix list."""

    def __init__(self, violations: list[str]):
        self.violations = list(violations)
        joined = "\n  - ".join(self.violations)
        super().__init__(f"invalid intel config ({len(self.violations)} problem(s)):\n  - {joined}")


class RegistryError(IntelError):
    """Duplicate or unknown registry key."""


class StoreError(IntelError):
    """Bar/feature/score store failure (corrupt partition, write conflict)."""


class ComputeError(IntelError):
    """A feature engine failed on inputs that should have been computable."""


class DataError(IntelError):
    """Base for provider/data-layer failures."""


class DataUnavailable(DataError):
    """The provider cannot supply this data at all (missing capability,
    unknown symbol, empty response). Not retryable."""


class RateLimited(DataError):
    """Provider throttled us. Retryable after `retry_after` seconds."""

    def __init__(self, message: str = "rate limited", retry_after: float = 60.0):
        super().__init__(message)
        self.retry_after = float(retry_after)


class StaleData(DataError):
    """Data exists but is older than the caller's freshness requirement."""


#: exception class -> machine-readable failure kind
_KINDS: tuple[tuple[type[Exception], str], ...] = (
    (DataUnavailable, "data_unavailable"),
    (RateLimited, "rate_limited"),
    (StaleData, "stale_data"),
    (ComputeError, "compute_error"),
    (StoreError, "store_error"),
    (ConfigError, "config_error"),
)


@dataclass(frozen=True)
class FailureRecord:
    """One symbol/engine failure, as data. Travels in FeatureFrames and
    SweepReports; renders in the UI as provenance for an N/A cell."""

    symbol: str
    engine: str
    kind: str          # machine-readable, e.g. "data_unavailable"
    detail: str        # human-readable, one line
    as_of: str         # ISO-8601 timestamp (string keeps this module stdlib-only)

    @classmethod
    def from_exception(cls, symbol: str, engine: str, exc: Exception, as_of: str) -> "FailureRecord":
        kind = next((k for klass, k in _KINDS if isinstance(exc, klass)), "error")
        detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        return cls(symbol=symbol, engine=engine, kind=kind, detail=detail, as_of=as_of)
