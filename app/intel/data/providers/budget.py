"""Rate budgeting + circuit breaking, per provider (ARCHITECTURE.md D9).

Both are clock-injected and non-blocking by design: they DECIDE, callers
sleep. That keeps them exactly testable with FrozenClock and keeps sleeping
policy (and cancellation) in the orchestration layer where it belongs.
"""

from __future__ import annotations

from app.intel.core.clock import Clock, SystemClock


class RateBudget:
    """Token bucket: `calls_per_minute` sustained, bursting up to `burst`
    (default: one minute's worth). try_acquire() spends a token if available;
    wait_time() says how long until it would succeed."""

    def __init__(self, calls_per_minute: float, burst: float | None = None,
                 clock: Clock | None = None):
        if calls_per_minute <= 0:
            raise ValueError("calls_per_minute must be > 0")
        self._rate = calls_per_minute / 60.0          # tokens per second
        self._capacity = float(burst if burst is not None else calls_per_minute)
        self._clock = clock or SystemClock()
        self._tokens = self._capacity
        self._last_refill = self._clock.now()

    def _refill(self) -> None:
        now = self._clock.now()
        elapsed = (now - self._last_refill).total_seconds()
        if elapsed > 0:
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last_refill = now

    def try_acquire(self, n: float = 1.0) -> bool:
        self._refill()
        if self._tokens >= n:
            self._tokens -= n
            return True
        return False

    def wait_time(self, n: float = 1.0) -> float:
        """Seconds until try_acquire(n) would succeed (0.0 = right now)."""
        self._refill()
        deficit = n - self._tokens
        return 0.0 if deficit <= 0 else deficit / self._rate

    @property
    def available(self) -> float:
        self._refill()
        return self._tokens


class CircuitBreaker:
    """Closed -> (N consecutive failures) -> open -> (cooldown) -> half-open
    (one probe) -> closed on success / open again on failure.

    Protects a rate-limited upstream from hammering during an outage, and
    makes the outage visible as state instead of as mysterious slowness."""

    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self, failure_threshold: int = 5, cooldown_seconds: float = 300.0,
                 clock: Clock | None = None):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock or SystemClock()
        self._failures = 0
        self._opened_at = None
        self._probing = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return self.CLOSED
        elapsed = (self._clock.now() - self._opened_at).total_seconds()
        return self.HALF_OPEN if elapsed >= self._cooldown else self.OPEN

    def allow(self) -> bool:
        """May a call proceed right now? In half-open, exactly one probe is
        allowed through until its outcome is recorded."""
        state = self.state
        if state == self.CLOSED:
            return True
        if state == self.HALF_OPEN and not self._probing:
            self._probing = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._probing = False

    def record_failure(self) -> None:
        self._probing = False
        if self._opened_at is not None:
            # Failed while open/half-open (the probe) -> restart the cooldown.
            self._opened_at = self._clock.now()
            return
        self._failures += 1
        if self._failures >= self._threshold:
            self._opened_at = self._clock.now()
