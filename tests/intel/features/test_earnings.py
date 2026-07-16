"""Milestone 10 gates (earnings): surprise/streak/PEAD oracles, calendar
math, the TTL-cached budgeted fetcher, engine contract."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.clock import FrozenClock
from app.intel.core.types import Capability, Pillar
from app.intel.data.cache import TTLCache
from app.intel.data.providers.budget import RateBudget
from app.intel.features.base import SweepContext
from app.intel.features.earnings import (
    SPECS,
    EarningsEngine,
    earnings_features,
    fetch_earnings_payload,
)
from app.intel.features.registry import engine_registry

AS_OF = pd.Timestamp("2026-07-10")


def bars_stub(symbols):
    idx = pd.date_range("2026-07-01", periods=5, freq="B")
    frame = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0,
                          "Close": 1.0, "Volume": 1.0}, index=idx)
    return {s: frame for s in symbols}


def record(next_report=None, surprises=()):
    return {"next_report": next_report, "surprises": list(surprises)}


# ---- feature oracles --------------------------------------------------------------

def test_days_to_report():
    m = earnings_features(record(next_report="2026-07-24"), AS_OF)
    assert m["earn_days_to_report"] == pytest.approx(14.0)
    past = earnings_features(record(next_report="2026-07-01"), AS_OF)
    assert math.isnan(past["earn_days_to_report"])       # past date is not "next"
    none = earnings_features(record(next_report=None), AS_OF)
    assert math.isnan(none["earn_days_to_report"])


def test_surprise_streak_counts_consecutive_beats():
    surprises = [{"date": "2026-07-05", "surprise_pct": 4.0},
                 {"date": "2026-04-05", "surprise_pct": 1.5},
                 {"date": "2026-01-05", "surprise_pct": -2.0},
                 {"date": "2025-10-05", "surprise_pct": 6.0}]
    m = earnings_features(record(surprises=surprises), AS_OF)
    assert m["earn_last_surprise_pct"] == pytest.approx(4.0)
    assert m["earn_surprise_streak"] == 2.0              # stops at the miss


def test_pead_window_states():
    fresh_beat = [{"date": "2026-07-05", "surprise_pct": 5.0}]     # 5 days ago
    assert earnings_features(record(surprises=fresh_beat), AS_OF)["earn_pead_window"] == 1.0

    fresh_miss = [{"date": "2026-07-05", "surprise_pct": -5.0}]
    assert earnings_features(record(surprises=fresh_miss), AS_OF)["earn_pead_window"] == -1.0

    tiny = [{"date": "2026-07-05", "surprise_pct": 1.0}]           # inside noise band
    assert earnings_features(record(surprises=tiny), AS_OF)["earn_pead_window"] == 0.0

    old_beat = [{"date": "2026-06-01", "surprise_pct": 8.0}]       # window expired
    assert earnings_features(record(surprises=old_beat), AS_OF)["earn_pead_window"] == 0.0


def test_no_history_degrades_to_nan():
    m = earnings_features(record(next_report="2026-08-01"), AS_OF)
    assert math.isnan(m["earn_last_surprise_pct"])
    assert math.isnan(m["earn_surprise_streak"])
    assert m["earn_pead_window"] == 0.0
    assert m["earn_days_to_report"] == pytest.approx(22.0)


# ---- fetcher: TTL cache + budget ---------------------------------------------------

class CountingProvider:
    def __init__(self):
        self.calls = 0

    def fetch_earnings(self, symbol):
        self.calls += 1
        if symbol == "BAD":
            return None
        return record(next_report="2026-07-24",
                      surprises=[{"date": "2026-07-01", "surprise_pct": 3.0}])


def test_fetcher_reads_through_ttl_cache():
    clock = FrozenClock("2026-07-10T09:00:00+00:00")
    cache = TTLCache(clock=clock)
    provider = CountingProvider()

    first, missed = fetch_earnings_payload(["A", "B"], provider, cache=cache)
    assert set(first) == {"A", "B"} and missed == [] and provider.calls == 2

    again, _ = fetch_earnings_payload(["A", "B"], provider, cache=cache)
    assert set(again) == {"A", "B"}
    assert provider.calls == 2, "same-day refetch must be served from cache"

    clock.advance(25 * 3600)                              # TTL expired
    fetch_earnings_payload(["A"], provider, cache=cache)
    assert provider.calls == 3


def test_fetcher_stops_at_budget_and_returns_tail():
    clock = FrozenClock("2026-07-10T09:00:00+00:00")
    budget = RateBudget(calls_per_minute=60, burst=2, clock=clock)
    provider = CountingProvider()
    payload, unfetched = fetch_earnings_payload(
        ["A", "B", "C", "D"], provider, budget=budget)
    assert provider.calls == 2
    assert set(payload) == {"A", "B"}
    assert unfetched == ["C", "D"], "the unfetched tail is returned, not guessed"


def test_fetcher_failed_symbol_not_fabricated():
    payload, unfetched = fetch_earnings_payload(["BAD", "A"], CountingProvider())
    assert "BAD" not in payload and "A" in payload
    assert unfetched == []                                # BAD was attempted


# ---- engine contract ------------------------------------------------------------------

def test_engine_contract_and_coverage():
    engine = engine_registry.get("earnings")
    assert engine.pillar == Pillar.EARNINGS
    assert engine.requires() == Capability.EARNINGS

    payload = {"A": record(surprises=[{"date": "2026-07-05", "surprise_pct": 5.0}])}
    ctx = SweepContext(as_of=AS_OF, earnings=payload)
    out = engine.compute(ctx, bars_stub(["A", "B"]))
    assert list(out.df.index) == ["A"], "uncovered symbol must be ABSENT"
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    assert out.df.loc["A", "earn_pead_window"] == 1.0


def test_no_payload_is_empty_frame():
    engine = EarningsEngine()
    assert engine.compute(SweepContext(as_of=AS_OF), bars_stub(["A"])).df.empty
