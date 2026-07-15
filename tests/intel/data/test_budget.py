import pytest

from app.intel.core.clock import FrozenClock
from app.intel.data.providers.budget import CircuitBreaker, RateBudget


@pytest.fixture
def clock():
    return FrozenClock("2026-07-15T09:30:00+00:00")


# ---- RateBudget ----------------------------------------------------------------

def test_burst_then_deny(clock):
    budget = RateBudget(calls_per_minute=60, clock=clock)
    for _ in range(60):
        assert budget.try_acquire()
    assert not budget.try_acquire()


def test_refills_over_time(clock):
    budget = RateBudget(calls_per_minute=60, clock=clock)  # 1 token/sec
    while budget.try_acquire():
        pass
    clock.advance(2.0)
    assert budget.try_acquire()
    assert budget.try_acquire()
    assert not budget.try_acquire()


def test_wait_time(clock):
    budget = RateBudget(calls_per_minute=60, clock=clock)
    while budget.try_acquire():
        pass
    assert budget.wait_time() == pytest.approx(1.0)
    clock.advance(0.25)
    assert budget.wait_time() == pytest.approx(0.75)
    clock.advance(0.75)
    assert budget.wait_time() == 0.0


def test_capacity_never_exceeded(clock):
    budget = RateBudget(calls_per_minute=60, burst=5, clock=clock)
    clock.advance(3600)  # an hour idle must not bank more than the burst
    assert budget.available == pytest.approx(5.0)


def test_invalid_rate_rejected():
    with pytest.raises(ValueError):
        RateBudget(calls_per_minute=0)


# ---- CircuitBreaker --------------------------------------------------------------

def test_opens_after_threshold(clock):
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=300, clock=clock)
    assert breaker.state == CircuitBreaker.CLOSED
    for _ in range(3):
        assert breaker.allow()
        breaker.record_failure()
    assert breaker.state == CircuitBreaker.OPEN
    assert not breaker.allow()


def test_half_open_single_probe_then_close(clock):
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=300, clock=clock)
    breaker.record_failure()
    assert not breaker.allow()
    clock.advance(300)
    assert breaker.state == CircuitBreaker.HALF_OPEN
    assert breaker.allow()          # exactly one probe
    assert not breaker.allow()      # no second call while probe outstanding
    breaker.record_success()
    assert breaker.state == CircuitBreaker.CLOSED
    assert breaker.allow()


def test_half_open_probe_failure_reopens(clock):
    breaker = CircuitBreaker(failure_threshold=1, cooldown_seconds=300, clock=clock)
    breaker.record_failure()
    clock.advance(300)
    assert breaker.allow()
    breaker.record_failure()        # probe failed -> cooldown restarts
    assert breaker.state == CircuitBreaker.OPEN
    clock.advance(299)
    assert not breaker.allow()
    clock.advance(1)
    assert breaker.allow()


def test_success_resets_failure_count(clock):
    breaker = CircuitBreaker(failure_threshold=3, cooldown_seconds=300, clock=clock)
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == CircuitBreaker.CLOSED  # never hit 3 consecutive
