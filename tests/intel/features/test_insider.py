"""Milestone 11 gates (insider): open-market-only dollar math, cluster-buy
detection, PIT window discipline, coverage semantics, the shared fetcher."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.clock import FrozenClock
from app.intel.core.types import Capability, Pillar
from app.intel.data.cache import TTLCache
from app.intel.data.providers.budget import RateBudget
from app.intel.features.base import SweepContext
from app.intel.features.insider import (
    SPECS,
    InsiderEngine,
    fetch_insider_payload,
    insider_features,
)
from app.intel.features.registry import engine_registry

AS_OF = pd.Timestamp("2026-07-10")


def bars_stub(symbols):
    idx = pd.date_range("2026-07-01", periods=5, freq="B")
    frame = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0,
                          "Close": 1.0, "Volume": 1.0}, index=idx)
    return {s: frame for s in symbols}


def txn(date, change, price=10.0, code="P", name="ALICE"):
    return {"date": date, "change": change, "price": price,
            "code": code, "name": name}


# ---- feature oracles --------------------------------------------------------------

def test_net_buy_dollars_open_market_only():
    record = {"transactions": [
        txn("2026-07-01", 1000, price=10.0, code="P", name="A"),   # +$10,000
        txn("2026-06-20", -200, price=25.0, code="S", name="B"),   # -$5,000
        txn("2026-06-15", 5000, price=10.0, code="A", name="C"),   # grant: excluded
        txn("2026-06-10", 3000, price=10.0, code="M", name="D"),   # exercise: excluded
    ]}
    m = insider_features(record, AS_OF)
    assert m["insider_net_buy_usd_90d"] == pytest.approx(5000.0)
    assert m["insider_buy_ratio_90d"] == pytest.approx(10000.0 / 15000.0)
    assert m["insider_buyers_90d"] == 1.0
    assert m["insider_sellers_90d"] == 1.0


def test_ratio_is_nan_when_no_open_market_activity():
    grants_only = {"transactions": [txn("2026-07-01", 5000, code="A")]}
    m = insider_features(grants_only, AS_OF)
    assert math.isnan(m["insider_buy_ratio_90d"]), "0/0 is not a ratio"
    assert m["insider_net_buy_usd_90d"] == 0.0
    assert m["insider_buyers_90d"] == 0.0


def test_cluster_buy_needs_three_distinct_buyers_within_30_days():
    clustered = {"transactions": [
        txn("2026-07-01", 100, name="A"),
        txn("2026-06-20", 100, name="B"),
        txn("2026-06-10", 100, name="C"),
    ]}
    assert insider_features(clustered, AS_OF)["insider_cluster_buy"] == 1.0

    spread_out = {"transactions": [
        txn("2026-07-01", 100, name="A"),
        txn("2026-05-25", 100, name="B"),          # >30d before the third
        txn("2026-04-20", 100, name="C"),
    ]}
    assert insider_features(spread_out, AS_OF)["insider_cluster_buy"] == 0.0

    same_person = {"transactions": [
        txn("2026-07-01", 100, name="A"),
        txn("2026-06-25", 100, name="A"),
        txn("2026-06-20", 100, name="a"),          # case-folded: same buyer
    ]}
    m = insider_features(same_person, AS_OF)
    assert m["insider_cluster_buy"] == 0.0
    assert m["insider_buyers_90d"] == 1.0


def test_pit_window_excludes_future_and_stale_transactions():
    record = {"transactions": [
        txn("2026-07-15", 1000, name="FUTURE"),    # after as_of: invisible
        txn("2026-07-01", 100, name="IN"),
        txn("2026-01-01", 9999, name="OLD"),       # outside the 90d window
    ]}
    m = insider_features(record, AS_OF)
    assert m["insider_buyers_90d"] == 1.0
    assert m["insider_net_buy_usd_90d"] == pytest.approx(1000.0)


def test_missing_price_counts_breadth_but_not_dollars():
    record = {"transactions": [txn("2026-07-01", 100, price=None, name="A")]}
    m = insider_features(record, AS_OF)
    assert m["insider_net_buy_usd_90d"] == 0.0     # dollars unknowable, not invented
    assert m["insider_buyers_90d"] == 1.0


def test_quiet_record_is_zeros_not_nan():
    m = insider_features({"transactions": []}, AS_OF)
    assert m["insider_net_buy_usd_90d"] == 0.0
    assert m["insider_buyers_90d"] == 0.0
    assert m["insider_cluster_buy"] == 0.0
    assert math.isnan(m["insider_buy_ratio_90d"])


# ---- engine contract ---------------------------------------------------------------

def test_engine_contract_and_coverage():
    engine = engine_registry.get("insider")
    assert engine.pillar == Pillar.INSIDER
    assert engine.requires() == Capability.INSIDER

    payload = {"A": {"transactions": [txn("2026-07-01", 100)]}}
    ctx = SweepContext(as_of=AS_OF, insider=payload)
    out = engine.compute(ctx, bars_stub(["A", "B"]))
    assert list(out.df.index) == ["A"], "uncovered symbol must be ABSENT"
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)


def test_no_payload_is_empty_frame():
    engine = InsiderEngine()
    assert engine.compute(SweepContext(as_of=AS_OF), bars_stub(["A"])).df.empty


def test_selling_is_contextual_never_scored():
    spec = {s.key: s for s in SPECS}["insider_sellers_90d"]
    assert spec.higher_is_better is None


# ---- fetcher (shared read-through path) ---------------------------------------------

class CountingProvider:
    def __init__(self):
        self.calls = 0

    def fetch_insider(self, symbol):
        self.calls += 1
        return {"transactions": []}


def test_fetcher_ttl_cache_and_budget_tail():
    clock = FrozenClock("2026-07-10T09:00:00+00:00")
    cache = TTLCache(clock=clock)
    provider = CountingProvider()

    fetch_insider_payload(["A", "B"], provider, cache=cache)
    fetch_insider_payload(["A", "B"], provider, cache=cache)
    assert provider.calls == 2, "same-day refetch must be served from cache"

    budget = RateBudget(calls_per_minute=60, burst=1, clock=clock)
    payload, unfetched = fetch_insider_payload(
        ["C", "D"], CountingProvider(), budget=budget)
    assert list(payload) == ["C"] and unfetched == ["D"]
