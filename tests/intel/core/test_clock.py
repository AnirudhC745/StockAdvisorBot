import datetime as dt

from app.intel.core.clock import UTC, Clock, FrozenClock, SystemClock


def test_system_clock_is_utc_aware():
    now = SystemClock().now()
    assert now.tzinfo is not None
    assert now.utcoffset() == dt.timedelta(0)
    assert SystemClock().today() == now.date()


def test_frozen_clock_is_deterministic():
    clock = FrozenClock("2026-07-15T14:30:00+00:00")
    assert clock.now() == clock.now()
    assert clock.now() == dt.datetime(2026, 7, 15, 14, 30, tzinfo=UTC)
    assert clock.today() == dt.date(2026, 7, 15)


def test_frozen_clock_naive_input_assumed_utc():
    clock = FrozenClock(dt.datetime(2026, 1, 2, 9, 0))
    assert clock.now().tzinfo is not None
    assert clock.now().hour == 9


def test_frozen_clock_normalizes_other_timezones():
    eastern = dt.timezone(dt.timedelta(hours=-5))
    clock = FrozenClock(dt.datetime(2026, 1, 2, 9, 0, tzinfo=eastern))
    assert clock.now() == dt.datetime(2026, 1, 2, 14, 0, tzinfo=UTC)


def test_advance_and_set():
    clock = FrozenClock("2026-07-15T00:00:00")
    clock.advance(90)                       # seconds
    assert clock.now().minute == 1 and clock.now().second == 30
    clock.advance(dt.timedelta(days=1))     # timedelta
    assert clock.today() == dt.date(2026, 7, 16)
    clock.set("2026-01-01T00:00:00")
    assert clock.today() == dt.date(2026, 1, 1)


def test_both_satisfy_protocol():
    assert isinstance(SystemClock(), Clock)
    assert isinstance(FrozenClock("2026-01-01T00:00:00"), Clock)
