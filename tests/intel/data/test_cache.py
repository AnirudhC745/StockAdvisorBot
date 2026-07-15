import pandas as pd
import pytest

from app.intel.core.clock import FrozenClock
from app.intel.data.cache import TTLCache, bars_fingerprint


@pytest.fixture
def clock():
    return FrozenClock("2026-07-15T09:30:00+00:00")


# ---- TTLCache -------------------------------------------------------------------

def test_put_get_within_ttl(clock):
    cache = TTLCache(clock=clock)
    cache.put("bars", "AAPL", {"x": 1})
    assert cache.get("bars", "AAPL", ttl_seconds=900) == {"x": 1}


def test_expiry_is_read_time(clock):
    cache = TTLCache(clock=clock)
    cache.put("bars", "AAPL", 1)
    clock.advance(600)
    # Same entry: fresh for a 900s consumer, stale for a 300s consumer.
    assert cache.get("bars", "AAPL", ttl_seconds=900) == 1
    assert cache.get("bars", "AAPL", ttl_seconds=300) is None


def test_disk_persistence_across_instances(tmp_path, clock):
    first = TTLCache(root=tmp_path, clock=clock)
    first.put("profiles", "NVDA", {"pe": 30.0})
    second = TTLCache(root=tmp_path, clock=clock)   # cold memory, warm disk
    assert second.get("profiles", "NVDA", ttl_seconds=900) == {"pe": 30.0}


def test_purge_namespace(tmp_path, clock):
    cache = TTLCache(root=tmp_path, clock=clock)
    cache.put("news", "AAPL", 1)
    cache.put("bars", "AAPL", 2)
    cache.purge("news")
    assert cache.get("news", "AAPL", ttl_seconds=1e9) is None
    assert cache.get("bars", "AAPL", ttl_seconds=1e9) == 2


def test_memory_only_mode(clock):
    cache = TTLCache(root=None, clock=clock)
    cache.put("x", "k", 1)
    assert cache.get("x", "k", ttl_seconds=10) == 1


# ---- bars_fingerprint --------------------------------------------------------------

def _bars(n=50, bump=0.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="B")
    close = pd.Series(range(n), index=idx, dtype=float) + 100 + bump
    return pd.DataFrame({"Close": close, "Volume": 1000.0})


def test_fingerprint_stable_for_same_data():
    assert bars_fingerprint(_bars()) == bars_fingerprint(_bars())


def test_fingerprint_changes_on_append():
    assert bars_fingerprint(_bars(50)) != bars_fingerprint(_bars(51))


def test_fingerprint_changes_on_value_mutation():
    a, b = _bars(), _bars()
    b.iloc[-1, b.columns.get_loc("Close")] += 0.01  # today's partial bar updated
    assert bars_fingerprint(a) != bars_fingerprint(b)
    assert bars_fingerprint(a)[:2] == bars_fingerprint(b)[:2]  # same ts + len — digest catches it


def test_fingerprint_empty_and_none():
    assert bars_fingerprint(None) == ("", 0, 0)
    assert bars_fingerprint(pd.DataFrame()) == ("", 0, 0)
