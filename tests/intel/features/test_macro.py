"""Milestone 12 gates (macro): regime state machine on synthetic regimes,
breadth golden math, rotation ranks, PIT truncation invariance, the
broadcast join, and the batched sector-ETF payload fetcher."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.clock import FrozenClock
from app.intel.core.types import Pillar
from app.intel.data.cache import TTLCache
from app.intel.features.base import SweepContext
from app.intel.features.macro import (
    BREADTH_SLOW,
    RS_FAST_BARS,
    SECTOR_ETFS,
    SPECS,
    MacroEngine,
    breadth_above_sma,
    fetch_sector_etf_payload,
    rotation_ranks,
    sector_rs,
    spy_realized_vol_pct,
    spy_trend_state,
)
from app.intel.features.registry import engine_registry

AS_OF = pd.Timestamp("2026-07-10")
IDX = pd.date_range(end="2026-07-10", periods=300, freq="B")


def series(values) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float), index=IDX[-len(values):])


def flat_then(last_values, base=100.0, total=300):
    values = [base] * (total - len(last_values)) + list(last_values)
    return series(values)


# ---- regime state machine ----------------------------------------------------------

def test_regime_bull_bear_chop():
    bull = series(np.linspace(100, 200, 300))            # rising: close>50>200
    assert spy_trend_state(bull, AS_OF) == 1.0

    bear = series(np.linspace(200, 100, 300))            # falling: close<50<200
    assert spy_trend_state(bear, AS_OF) == -1.0

    rng = np.random.default_rng(7)
    chop = series(100 + np.sin(np.linspace(0, 40, 300)) + rng.normal(0, 0.01, 300))
    assert spy_trend_state(chop, AS_OF) in (0.0, 1.0, -1.0)
    fresh_v = series(list(np.linspace(200, 100, 270)) + list(np.linspace(100, 150, 30)))
    assert spy_trend_state(fresh_v, AS_OF) == 0.0, \
        "a fresh V-bottom (close>SMA50 but SMA50<SMA200) is mixed, not risk-on"

    thin = series([100.0] * (BREADTH_SLOW - 10))         # not enough history
    assert math.isnan(spy_trend_state(thin, AS_OF))
    assert math.isnan(spy_trend_state(None, AS_OF))


def test_realized_vol_oracle():
    calm = series([100.0 * (1.001 ** i) for i in range(60)])   # ~constant ret
    assert spy_realized_vol_pct(calm, AS_OF) == pytest.approx(0.0, abs=1e-6)

    daily = 0.02
    alternating = [100.0]
    for i in range(59):
        alternating.append(alternating[-1] * (1 + (daily if i % 2 else -daily)))
    vol = spy_realized_vol_pct(series(alternating), AS_OF)
    assert vol == pytest.approx(2.0 * math.sqrt(252) * 100 * 0.01, rel=0.15)
    assert math.isnan(spy_realized_vol_pct(series([100.0] * 10), AS_OF))


# ---- breadth golden ----------------------------------------------------------------

def bars_from_closes(closes_by_symbol):
    out = {}
    for symbol, closes in closes_by_symbol.items():
        c = series(closes)
        out[symbol] = pd.DataFrame({"Open": c, "High": c, "Low": c,
                                    "Close": c, "Volume": 1e6}, index=c.index)
    return out


def test_breadth_golden():
    bars = bars_from_closes({
        "UP": np.linspace(100, 200, 300),      # above both SMAs
        "DOWN": np.linspace(200, 100, 300),    # below both
        "THIN": [100.0] * 40,                  # <50 bars: excluded entirely
    })
    assert breadth_above_sma(bars, AS_OF, 50) == pytest.approx(0.5)
    assert breadth_above_sma(bars, AS_OF, 200) == pytest.approx(0.5)
    assert math.isnan(breadth_above_sma(
        bars_from_closes({"THIN": [100.0] * 10}), AS_OF, 50))


# ---- sector RS + rotation ranks ------------------------------------------------------

def test_sector_rs_oracle():
    bench = flat_then([100.0] * 30)                       # flat SPY: RS = ETF return
    hot = flat_then(list(np.linspace(100, 110, RS_FAST_BARS + 1)))  # +10% over 21 bars
    rs = sector_rs(hot, bench, AS_OF, RS_FAST_BARS)
    assert rs == pytest.approx(10.0, rel=0.01)
    assert math.isnan(sector_rs(None, bench, AS_OF, RS_FAST_BARS))
    assert math.isnan(sector_rs(series([100.0] * 5), bench, AS_OF, RS_FAST_BARS))


def test_rotation_ranks_order_and_nan_rules():
    ranks = rotation_ranks({"Tech": 5.0, "Energy": -3.0, "Util": 1.0,
                            "Ghost": math.nan})
    assert ranks["Tech"] == 1.0 and ranks["Energy"] == 0.0
    assert ranks["Util"] == pytest.approx(0.5)
    assert math.isnan(ranks["Ghost"]), "never ranked on invented strength"
    assert all(math.isnan(v) for v in rotation_ranks({"One": 2.0}).values()), \
        "a single sector cannot be ranked against itself"


# ---- PIT truncation invariance -------------------------------------------------------

def test_truncation_invariance():
    """Feeding the engine series that extend PAST as_of must change nothing —
    the engine's own PIT gate does the cutting."""
    full_idx = pd.date_range(end="2026-08-28", periods=335, freq="B")
    rng = np.random.default_rng(3)
    walk = 100 + rng.normal(0, 1, 335).cumsum()
    long_bench = pd.Series(walk, index=full_idx)
    cut_bench = long_bench.loc[:AS_OF]

    assert spy_trend_state(long_bench, AS_OF) == spy_trend_state(cut_bench, AS_OF)
    assert spy_realized_vol_pct(long_bench, AS_OF) == \
        pytest.approx(spy_realized_vol_pct(cut_bench, AS_OF))
    assert sector_rs(long_bench, long_bench, AS_OF, RS_FAST_BARS) == \
        pytest.approx(sector_rs(cut_bench, cut_bench, AS_OF, RS_FAST_BARS))


def test_tz_aware_series_are_handled():
    aware = pd.Series(np.linspace(100, 200, 300),
                      index=IDX.tz_localize("UTC"))
    assert spy_trend_state(aware, AS_OF) == 1.0


# ---- engine contract: the broadcast join ---------------------------------------------

def test_engine_broadcast_join():
    engine = engine_registry.get("macro")
    assert engine.pillar == Pillar.MACRO

    bars = bars_from_closes({
        "TECH1": np.linspace(100, 150, 300),
        "TECH2": np.linspace(100, 120, 300),
        "OIL1": np.linspace(150, 100, 300),
        "NOSEC": np.linspace(100, 110, 300),
    })
    bench = flat_then([100.0] * 80)
    etf = {"Technology": flat_then(list(np.linspace(100, 112, 70))),
           "Energy": flat_then(list(np.linspace(100, 95, 70)))}
    ctx = SweepContext(
        as_of=AS_OF, benchmark_close=bench,
        sector_by_symbol={"TECH1": "Technology", "TECH2": "Technology",
                          "OIL1": "Energy"},
        sector_etf_close=etf)
    out = engine.compute(ctx, bars)

    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    assert set(out.df.index) == set(bars), "macro covers EVERY swept symbol"

    # Same sector -> identical broadcast values; ranks ordered by strength.
    assert out.df.loc["TECH1", "macro_sector_rs_1m"] == \
        out.df.loc["TECH2", "macro_sector_rs_1m"]
    assert out.df.loc["TECH1", "macro_sector_rotation_rank"] == 1.0
    assert out.df.loc["OIL1", "macro_sector_rotation_rank"] == 0.0

    # Unknown sector: rotation NaN, market weather still present.
    assert math.isnan(out.df.loc["NOSEC", "macro_sector_rs_1m"])
    assert not math.isnan(out.df.loc["NOSEC", "macro_breadth_above_50dma"])

    # Market-wide values identical everywhere.
    assert out.df["macro_breadth_above_200dma"].nunique() == 1


def test_engine_without_payload_still_reports_weather():
    """No ETF payload, no benchmark: breadth (from bars alone) must still
    compute — macro never becomes a silent skip just because fetches failed."""
    engine = MacroEngine()
    bars = bars_from_closes({"A": np.linspace(100, 150, 300)})
    out = engine.compute(SweepContext(as_of=AS_OF), bars)
    assert out.df.loc["A", "macro_breadth_above_50dma"] == 1.0
    assert math.isnan(out.df.loc["A", "macro_spy_trend_state"])
    assert math.isnan(out.df.loc["A", "macro_sector_rs_1m"])


def test_scoring_stance():
    by_key = {s.key: s for s in SPECS}
    assert by_key["macro_sector_rs_1m"].higher_is_better is True
    assert by_key["macro_sector_rotation_rank"].higher_is_better is True
    assert by_key["macro_breadth_above_50dma"].higher_is_better is None, \
        "market weather is context, not a cross-sectional signal"
    assert by_key["macro_spy_trend_state"].higher_is_better is None


# ---- payload fetcher ----------------------------------------------------------------

class CountingProvider:
    def __init__(self):
        self.calls = 0

    def fetch_bars(self, symbols, timeframe=None, period="1y", **kwargs):
        self.calls += 1
        self.requested = list(symbols)
        idx = pd.date_range(end="2026-07-10", periods=70, freq="B")
        frame = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0,
                              "Close": np.linspace(100, 110, 70),
                              "Volume": 1e6}, index=idx)
        return {s: frame for s in symbols if s != "XLRE"}   # one ETF missing


def test_fetch_sector_etf_payload_batches_and_caches():
    clock = FrozenClock("2026-07-10T09:00:00+00:00")
    cache = TTLCache(clock=clock)
    provider = CountingProvider()

    payload = fetch_sector_etf_payload(provider, cache=cache)
    assert provider.calls == 1, "ONE batched call for all sector ETFs"
    assert set(provider.requested) == set(SECTOR_ETFS.values())
    assert "Technology" in payload and isinstance(
        payload["Technology"], pd.Series)
    assert "Real Estate" not in payload, "missing ETF absent, never faked"

    fetch_sector_etf_payload(provider, cache=cache)
    assert provider.calls == 1, "12h TTL: second read is a cache hit"

    clock.advance(13 * 3600)
    fetch_sector_etf_payload(provider, cache=cache)
    assert provider.calls == 2


def test_fetch_sector_etf_payload_failure_is_empty():
    class Exploding:
        def fetch_bars(self, symbols, **kwargs):
            raise RuntimeError("boom")

    assert fetch_sector_etf_payload(Exploding()) == {}
