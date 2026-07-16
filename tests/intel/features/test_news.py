"""Milestone 9 gates: feature-math oracles from canned signals, coverage
semantics (quiet ≠ uncovered), the fetch planner/budgeted fetcher, the
history payload builder, and the engine contract."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.clock import FrozenClock
from app.intel.core.types import Capability, Pillar
from app.intel.data.providers.budget import RateBudget
from app.intel.features import news as news_mod
from app.intel.features.base import SweepContext
from app.intel.features.news import (
    SPECS,
    NewsEngine,
    fetch_news_signals,
    news_features,
    plan_news_fetch,
    signals_from_history,
)
from app.intel.features.registry import engine_registry

AS_OF = pd.Timestamp("2026-07-10 16:00:00")


def sig(signal="BUY", importance=80, days_ago=1.0, symbol="AAPL"):
    stamp = (AS_OF - pd.Timedelta(days=days_ago)).isoformat()
    return {"symbol": symbol, "signal": signal, "importance": importance,
            "confidence": 80, "timestamp": stamp}


# ---- feature math oracles ------------------------------------------------------------

def test_counts_and_window():
    signals = [sig("BUY", days_ago=1), sig("SELL", days_ago=2),
               sig("BUY", days_ago=6.5), sig("BUY", days_ago=9)]   # last: outside 7d
    m = news_features(signals, AS_OF)
    assert m["news_count_7d"] == 3.0
    assert m["news_buy_count_7d"] == 2.0
    assert m["news_sell_count_7d"] == 1.0


def test_net_signal_decay_math():
    signals = [sig("BUY", importance=100, days_ago=3.0)]           # one half-life
    m = news_features(signals, AS_OF)
    assert m["news_net_signal_7d"] == pytest.approx(0.5)

    opposed = [sig("BUY", importance=100, days_ago=0.0),
               sig("SELL", importance=100, days_ago=0.0)]
    assert news_features(opposed, AS_OF)["news_net_signal_7d"] == pytest.approx(0.0)

    fresh_beats_stale = [sig("BUY", importance=60, days_ago=0.0),
                         sig("SELL", importance=100, days_ago=6.0)]
    m = news_features(fresh_beats_stale, AS_OF)
    assert m["news_net_signal_7d"] == pytest.approx(0.6 - 1.0 * 0.5 ** 2)


def test_novelty_and_recency():
    fresh_only = [sig(days_ago=1.0)]
    m = news_features(fresh_only, AS_OF)
    assert m["news_novelty"] == 1.0                     # coverage began 1d ago
    assert m["news_recency_days"] == pytest.approx(1.0)

    old_coverage = [sig(days_ago=1.0), sig(days_ago=5.0)]
    assert news_features(old_coverage, AS_OF)["news_novelty"] == 0.0


def test_quiet_vs_uncovered_semantics():
    quiet = news_features([], AS_OF)                    # scanned, nothing found
    assert quiet["news_count_7d"] == 0.0
    assert quiet["news_net_signal_7d"] == 0.0
    assert math.isnan(quiet["news_max_importance_7d"])
    assert math.isnan(quiet["news_recency_days"])


def test_malformed_timestamps_are_dropped():
    m = news_features([{"symbol": "X", "signal": "BUY", "importance": 90,
                        "timestamp": "not-a-date"}], AS_OF)
    assert m["news_count_7d"] == 0.0


# ---- engine contract -------------------------------------------------------------------

def _bars_stub(symbols):
    idx = pd.date_range(end="2026-07-10", periods=5, freq="B")
    frame = pd.DataFrame({"Close": 100.0}, index=idx)
    return {s: frame for s in symbols}


def test_engine_pure_over_payload():
    engine = engine_registry.get("news")
    assert engine.pillar == Pillar.NEWS
    assert Capability.NEWS in engine.requires()

    bars = _bars_stub(["AAPL", "MSFT", "GHOST"])
    payload = {"AAPL": [sig()], "MSFT": [],            # MSFT scanned-and-quiet
               "DELISTED": [sig(symbol="DELISTED")]}   # not in universe
    ctx = SweepContext(as_of=AS_OF, news_signals=payload)
    out = engine.compute(ctx, bars)

    assert set(out.df.index) == {"AAPL", "MSFT"}       # GHOST absent, DELISTED filtered
    assert out.df.loc["AAPL", "news_buy_count_7d"] == 1.0
    assert out.df.loc["MSFT", "news_count_7d"] == 0.0
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)


def test_engine_without_payload_is_empty():
    engine = NewsEngine()
    out = engine.compute(SweepContext(as_of=AS_OF), _bars_stub(["AAPL"]))
    assert out.df.empty


# ---- fetch planner ---------------------------------------------------------------------

def test_plan_watchlist_first_then_liquidity():
    universe = ["A", "B", "C", "D", "E"]
    dollar_volume = {"A": 10.0, "B": 500.0, "C": 300.0, "D": 900.0, "E": 1.0}
    plan = plan_news_fetch(universe, watchlist=["C", "A"],
                           dollar_volume=dollar_volume, max_symbols=4)
    assert plan == ["C", "A", "D", "B"]                # watchlist order, then $vol desc


def test_plan_dedupes_and_caps():
    plan = plan_news_fetch(["A", "B"], watchlist=["A", "A"],
                           dollar_volume={}, max_symbols=1)
    assert plan == ["A"]


# ---- budgeted fetcher ------------------------------------------------------------------

class FakeNewsProvider:
    def __init__(self):
        self.calls = []

    def fetch_news(self, symbol, lookback_days=7):
        self.calls.append(symbol)
        return [f"article-{symbol}"]


def test_fetcher_respects_budget_and_reports_unfetched(monkeypatch):
    class FakeSignal:
        def to_record(self):
            return sig()

    import app.news_analyzer as analyzer
    monkeypatch.setattr(analyzer, "analyze",
                        lambda articles, settings: ([FakeSignal()], "rule_based"))

    clock = FrozenClock("2026-07-10T09:30:00+00:00")
    budget = RateBudget(calls_per_minute=60, burst=2, clock=clock)  # 2 tokens now
    provider = FakeNewsProvider()
    payload, unfetched = fetch_news_signals(
        ["A", "B", "C", "D"], provider, settings={}, budget=budget)

    assert provider.calls == ["A", "B"]                # budget stopped it cleanly
    assert set(payload) == {"A", "B"}
    assert unfetched == ["C", "D"]                     # reported, never guessed
    assert payload["A"][0]["signal"] == "BUY"


def test_fetcher_survives_a_bad_symbol(monkeypatch):
    import app.news_analyzer as analyzer
    monkeypatch.setattr(analyzer, "analyze",
                        lambda articles, settings: ([], "rule_based"))

    class Flaky(FakeNewsProvider):
        def fetch_news(self, symbol, lookback_days=7):
            if symbol == "BAD":
                raise RuntimeError("boom")
            return super().fetch_news(symbol, lookback_days)

    payload, unfetched = fetch_news_signals(["BAD", "OK"], Flaky(), settings={})
    assert payload["BAD"] == [] and "OK" in payload and unfetched == []


# ---- history payload builder --------------------------------------------------------------

def test_signals_from_history_watchlist_covered():
    state = {
        "watchlist": [{"symbol": "AAPL"}, {"symbol": "QUIET"}],
        "news_history": [sig(symbol="AAPL", days_ago=2),
                         sig(symbol="AAPL", days_ago=30),          # too old
                         sig(symbol="DISCOVERED", days_ago=1)],
        "discovery_history": [sig(symbol="FOUND", days_ago=3)],
    }
    payload = signals_from_history(state, AS_OF)
    assert len(payload["AAPL"]) == 1                   # 30d-old record filtered
    assert payload["QUIET"] == []                      # watched => covered & quiet
    assert len(payload["DISCOVERED"]) == 1
    assert len(payload["FOUND"]) == 1
    assert "GHOST" not in payload                      # unwatched, unseen => uncovered
