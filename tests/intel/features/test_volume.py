"""Milestone 6 gates: exact participation oracles, lookahead harness over
every series function (and the two new ta primitives), degradation, engine
contract, drift pin, perf budget."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.core.types import Pillar
from app.intel.features import ta
from app.intel.features import volume as vol
from app.intel.features.base import SweepContext
from app.intel.features.registry import engine_registry
from app.intel.features.volume import SPECS, VolumeEngine, volume_metrics
from tests.harness.lookahead import assert_no_lookahead

GOLDEN = Path(__file__).parent / "golden"
CASES = ["trend_up", "trend_down", "sideways_vol", "young_ipo",
         "gappy", "flat_price", "zero_volume", "penny"]


def make_bars(close, volume, high=None, low=None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    n = len(close)
    idx = pd.date_range("2024-01-02", periods=n, freq="B", name="Date")
    return pd.DataFrame({
        "Open": close,
        "High": close + 0.5 if high is None else np.asarray(high, dtype=float),
        "Low": close - 0.5 if low is None else np.asarray(low, dtype=float),
        "Close": close,
        "Volume": np.asarray(volume, dtype=float),
    }, index=idx)


@pytest.fixture(scope="module")
def bank():
    return {name: pd.read_parquet(GOLDEN / f"bars_{name}.parquet") for name in CASES}


# ---- exact oracles ---------------------------------------------------------------

def test_relative_volume_ladder():
    flat = make_bars(np.full(100, 100.0), np.full(100, 1e6))
    m = volume_metrics(flat)
    assert m["rel_volume_5d"] == pytest.approx(1.0)
    assert m["rel_volume_20d"] == pytest.approx(1.0)

    surged = np.full(100, 1e6)
    surged[-5:] = 2e6                                   # last week doubled
    m = volume_metrics(make_bars(np.full(100, 100.0), surged))
    expected = 2e6 / ((58 * 1e6 + 5 * 2e6) / 63)        # fast avg / slow avg
    assert m["rel_volume_5d"] == pytest.approx(expected, rel=1e-9)


def test_up_volume_share_exact():
    # Strict alternation: 3M shares on every up day, 1M on every down day.
    close = 100 + np.tile([0.0, 1.0], 40)               # up into odd bars
    volume = np.where(np.arange(80) % 2 == 1, 3e6, 1e6)
    m = volume_metrics(make_bars(close, volume))
    assert m["up_volume_share_20d"] == pytest.approx(0.75)   # 30M / 40M


def test_cmf_and_ad_slope_at_range_extremes():
    n = 60
    close = np.full(n, 100.0)
    all_at_high = make_bars(close, np.full(n, 1e6),
                            high=close, low=close - 2.0)     # close == high: CLV = +1
    m = volume_metrics(all_at_high)
    assert m["cmf_20"] == pytest.approx(1.0)
    assert m["ad_line_slope_20d"] == pytest.approx(100.0)

    all_at_low = make_bars(close, np.full(n, 1e6),
                           high=close + 2.0, low=close)      # close == low: CLV = -1
    m = volume_metrics(all_at_low)
    assert m["cmf_20"] == pytest.approx(-1.0)
    assert m["ad_line_slope_20d"] == pytest.approx(-100.0)


def test_flat_bars_contribute_zero_flow():
    n = 60
    close = np.full(n, 100.0)
    doji = make_bars(close, np.full(n, 1e6), high=close, low=close)  # H == L
    m = volume_metrics(doji)
    assert m["cmf_20"] == pytest.approx(0.0)


def test_avg_dollar_volume():
    m = volume_metrics(make_bars(np.full(40, 100.0), np.full(40, 1e6)))
    assert m["avg_dollar_volume_20d"] == pytest.approx(1e8)


def test_accumulation_and_distribution_day_counts():
    n = 100
    close = np.full(n, 100.0)
    close[90] = 101.0        # up day...
    close[91] = 100.0        # ...then a down day
    close[95] = 101.5        # another up day, but on NORMAL volume
    volume = np.full(n, 1e6)
    volume[90] = 2e6         # heavy up   -> accumulation day
    volume[91] = 2e6         # heavy down -> distribution day
    m = volume_metrics(make_bars(close, volume))
    assert m["accum_days_20d"] == 1.0
    assert m["dist_days_20d"] == 1.0


def test_breakout_volume_confirmation_states():
    def tape(break_volume):
        close = np.full(100, 100.0)
        close[92] = 105.0                                # clears the 20d high, 8 bars ago
        close[93:] = 104.0
        volume = np.full(100, 1e6)
        volume[92] = break_volume
        return make_bars(close, volume)

    confirmed = volume_metrics(tape(2e6))                # 2x avg >= 1.5x
    assert confirmed["breakout_volume_confirm"] == 1.0   # persists 10 bars
    suspect = volume_metrics(tape(1e6))                  # 1x avg < 1.5x
    assert suspect["breakout_volume_confirm"] == 0.0
    quiet = volume_metrics(make_bars(np.full(100, 100.0), np.full(100, 1e6)))
    assert math.isnan(quiet["breakout_volume_confirm"])  # no breakout at all


def test_breakout_confirm_expires_after_memory():
    close = np.full(100, 100.0)
    close[70] = 105.0                                    # breakout 29 bars ago
    close[71:] = 104.0
    volume = np.full(100, 1e6)
    volume[70] = 3e6
    m = volume_metrics(make_bars(close, volume))
    assert math.isnan(m["breakout_volume_confirm"])      # memory is 10 bars


# ---- causality -------------------------------------------------------------------

_SERIES_FNS = {
    "relative_volume_5": lambda b: vol.relative_volume(b["Volume"], 5),
    "up_volume_share": vol.up_volume_share,
    "ad_line_slope": vol.ad_line_slope,
    "big_volume_up": lambda b: vol.big_volume_days(b, "up"),
    "big_volume_down": lambda b: vol.big_volume_days(b, "down"),
    "breakout_volume_confirm": vol.breakout_volume_confirm,
    "ta_accumulation_distribution": ta.accumulation_distribution,
    "ta_chaikin_money_flow": lambda b: ta.chaikin_money_flow(b, 20),
}


@pytest.mark.parametrize("name", sorted(_SERIES_FNS))
def test_series_function_is_causal(name, bank):
    assert_no_lookahead(_SERIES_FNS[name], bank["sideways_vol"], min_history=90)


# ---- degradation & contract ---------------------------------------------------------

def test_short_history_degrades_to_nan():
    m = volume_metrics(make_bars(np.full(10, 100.0), np.full(10, 1e6)))
    assert set(m) == {s.key for s in SPECS}
    assert all(math.isnan(v) for v in m.values())


def test_zero_volume_stretch_never_fabricates(bank):
    m = volume_metrics(bank["zero_volume"])
    for key, value in m.items():
        assert not math.isinf(value), f"{key} blew up on zero-volume days"


def test_engine_contract(bank):
    engine = engine_registry.get("volume_flow")
    assert engine.pillar == Pillar.VOLUME and engine.cpu_bound
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    out = engine.compute(ctx, {"A": bank["trend_up"], "B": bank["young_ipo"]})
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    for spec in SPECS:
        assert spec.description.strip() and spec.lookback_bars >= 1


def test_engine_memoizes(bank):
    engine = VolumeEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    engine.compute(ctx, {"A": bank["trend_up"]})
    engine.compute(ctx, {"A": bank["trend_up"].copy()})
    assert engine.cache_info["hits"] == 1 and engine.cache_info["misses"] == 1


def test_golden_pin(bank):
    engine = VolumeEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    frame = engine.compute(ctx, bank).df
    pinned = pd.read_parquet(GOLDEN / "volume_golden.parquet")
    assert_frame_equal(frame, pinned)


@pytest.mark.perf
def test_five_thousand_symbols_within_budget():
    import time

    rng = np.random.default_rng(3)
    idx = pd.date_range(end="2026-07-10", periods=560, freq="B", name="Date")
    bars = {}
    for i in range(5000):
        close = np.maximum(100 + rng.normal(0, 1, 560).cumsum(), 1.0)
        bars[f"S{i:04d}"] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + 0.4, "Low": close - 0.4,
             "Close": close, "Volume": 1e6 + rng.integers(0, 5e5, 560)}, index=idx)

    engine = VolumeEngine()
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    start = time.perf_counter()
    out = engine.compute(ctx, bars)
    elapsed = time.perf_counter() - start
    assert len(out.df) == 5000 and not out.failures
    assert elapsed < 20.0, f"5k volume sweep took {elapsed:.1f}s (budget 20s)"
    print(f"\n5k-symbol volume sweep: {elapsed:.1f}s "
          f"({elapsed / 5000 * 1000:.2f} ms/symbol effective)")
