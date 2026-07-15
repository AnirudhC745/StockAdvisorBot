"""Clock abstraction — the keystone of point-in-time testability.

Every intel component that needs "now" receives a Clock instead of calling
datetime.now() directly. Production wires SystemClock; tests wire FrozenClock
so freshness windows, TTL caches, rate budgets, and PIT partitioning are all
deterministic. All times are tz-aware UTC.
"""

from __future__ import annotations

import datetime as dt
from typing import Protocol, runtime_checkable

UTC = dt.timezone.utc


@runtime_checkable
class Clock(Protocol):
    def now(self) -> dt.datetime:
        """Current instant, tz-aware UTC."""
        ...

    def today(self) -> dt.date:
        """Current UTC calendar date."""
        ...


class SystemClock:
    def now(self) -> dt.datetime:
        return dt.datetime.now(tz=UTC)

    def today(self) -> dt.date:
        return self.now().date()


class FrozenClock:
    """A clock that moves only when told to. Accepts a datetime (naive is
    assumed UTC) or an ISO-8601 string."""

    def __init__(self, at: dt.datetime | str):
        self._now = self._coerce(at)

    @staticmethod
    def _coerce(at: dt.datetime | str) -> dt.datetime:
        if isinstance(at, str):
            at = dt.datetime.fromisoformat(at)
        if at.tzinfo is None:
            at = at.replace(tzinfo=UTC)
        return at.astimezone(UTC)

    def now(self) -> dt.datetime:
        return self._now

    def today(self) -> dt.date:
        return self._now.date()

    def set(self, at: dt.datetime | str) -> None:
        self._now = self._coerce(at)

    def advance(self, by: dt.timedelta | float) -> None:
        """Move forward by a timedelta or a number of seconds."""
        if not isinstance(by, dt.timedelta):
            by = dt.timedelta(seconds=float(by))
        self._now += by
