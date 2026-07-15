"""Milestone 4 gates: hand-built scenario oracles for every structure
feature, the lookahead harness over every series function (swing
confirmation lag is the classic trap), NaN degradation, engine contract,
and a drift-pin golden."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.core.types import Pillar
from app.intel.features import structure as st
from app.intel.features.base import SweepContext
from app.intel.features.registry import engine_registry
from app.intel.features.structure import SPECS, StructureEngine, structure_metrics
from tests.harness.lookahead import assert_no_lookahead

GOLDEN = Path(__file__).parent / "golden"
CASES = ["trend_up", "trend_down", "sideways_vol", "young_ipo",
         "gappy", "flat_price", "zero_volume", "penny"]


def ohlc_from_close(close: np.ndarray, spread: float = 0.5) -> pd.DataFrame:
    idx = pd.date_range("2024-01-02", periods=len(close), freq="B", name="Date")
    return pd.DataFrame(
        {"Open": close, "High": close + spread, "Low": close - spread,
         "Close": close, "Volume": 1e6}, index=idx)


def zigzag(*anchors: tuple[int, float], n: int | None = None) -> np.ndarray:
    """Piecewise-linear close path through (bar, price) anchors."""
    n = n or anchors[-1][0] + 1
    xs, ys = zip(*anchors)
    return np.interp(np.arange(n), xs, ys)


@pytest.fixture(scope="module")
def bank():
    return {name: pd.read_parquet(GOLDEN / f"bars_{name}.parquet") for name in CASES}


# ---- swing pivots: level, confirmation lag, structure -------------------------------

def test_swing_high_level_and_confirmation_lag():
    close = zigzag((0, 100), (10, 110), (20, 95), (30, 108), (40, 98),
                   (50, 112), (58, 104))
    bars = ohlc_from_close(close)
    last_high, prev_high, last_low, prev_low = st.swing_levels(bars, k=3)

    # The bar-10 peak (High = 110.5) is only knowable at bar 13.
    assert math.isnan(last_high.iloc[12])
    assert last_high.iloc[13] == pytest.approx(110.5)
    assert last_high.iloc[20] == pytest.approx(110.5)     # still the latest known
    # By the end: highs 110.5 -> 108.5 -> 112.5, lows 94.5 -> 97.5.
    assert last_high.iloc[-1] == pytest.approx(112.5)
    assert prev_high.iloc[-1] == pytest.approx(108.5)
    assert last_low.iloc[-1] == pytest.approx(97.5)
    assert prev_low.iloc[-1] == pytest.approx(94.5)


def test_swing_structure_direction():
    up = ohlc_from_close(zigzag((0, 100), (10, 110), (20, 104), (30, 118),
                                (40, 110), (50, 126), (58, 118)))
    down = ohlc_from_close(zigzag((0, 130), (10, 118), (20, 124), (30, 108),
                                  (40, 114), (50, 96), (58, 104)))
    assert st.swing_structure(up).iloc[-1] == 1.0      # HH + HL
    assert st.swing_structure(down).iloc[-1] == -1.0   # LH + LL


def test_structure_metrics_distances():
    close = zigzag((0, 100), (10, 110), (20, 95), (30, 108), (40, 98),
                   (50, 112), (58, 104))
    m = structure_metrics(ohlc_from_close(close))
    assert m["swing_high_price"] == pytest.approx(112.5)
    assert m["swing_low_price"] == pytest.approx(97.5)
    assert m["dist_swing_high_pct"] == pytest.approx((104 / 112.5 - 1) * 100)
    assert m["dist_swing_low_pct"] == pytest.approx((104 / 97.5 - 1) * 100)


# ---- compression -------------------------------------------------------------------

def test_nr7_flags_narrowest_bar():
    close = np.full(40, 100.0)
    bars = ohlc_from_close(close, spread=1.0)          # TR = 2.0 everywhere...
    bars.loc[bars.index[25], "High"] = 100.25          # ...except bar 25: TR = 0.5
    bars.loc[bars.index[25], "Low"] = 99.75
    flags = st.nr7(bars)
    assert flags.iloc[25] == 1.0
    assert flags.iloc[24] == 0.0
    assert math.isnan(flags.iloc[3])                   # warm-up


def test_inside_day():
    bars = ohlc_from_close(np.full(20, 100.0))
    bars.loc[bars.index[10], ["High", "Low"]] = [105.0, 95.0]     # wide bar
    bars.loc[bars.index[11], ["High", "Low"]] = [104.0, 96.0]     # inside it
    bars.loc[bars.index[12], ["High", "Low"]] = [106.0, 96.0]     # breaks out
    series = st.inside_day(bars)
    assert series.iloc[11] == 1.0
    assert series.iloc[12] == 0.0
    assert math.isnan(series.iloc[0])


def test_tr_compression_contracts_below_one():
    close = np.full(60, 100.0)
    bars = ohlc_from_close(close, spread=2.0)
    tail = bars.index[-5:]
    bars.loc[tail, "High"] = 100.4                     # last 5 bars: tight
    bars.loc[tail, "Low"] = 99.6
    value = st.tr_compression(bars).iloc[-1]
    assert value < 0.5                                 # 5d avg well under 20d avg


def test_base_days_streak_and_reset():
    flat = ohlc_from_close(np.full(40, 100.0))
    streak = st.base_days(flat)
    assert streak.iloc[-1] == 21.0                     # counts from first valid SMA20

    burst = ohlc_from_close(np.append(np.full(39, 100.0), 120.0))  # +20% final bar
    assert st.base_days(burst).iloc[-1] == 0.0         # band broken -> streak reset


# ---- gaps & freshness ----------------------------------------------------------------

def test_gap_counts():
    close = np.full(60, 100.0)
    bars = ohlc_from_close(close)
    bars.loc[bars.index[50], "Open"] = 103.5           # +3.5% gap up
    bars.loc[bars.index[54], "Open"] = 96.0            # -4% gap down
    bars.loc[bars.index[57], "Open"] = 103.0           # +3% gap up
    ups, downs = st.gap_counts(bars)
    assert ups.iloc[-1] == 2.0
    assert downs.iloc[-1] == 1.0
    assert ups.iloc[45] == 0.0


def test_days_since_extremes():
    rising = ohlc_from_close(zigzag((0, 100), (59, 130)))
    assert st.days_since_extreme(rising["High"], 20, "high").iloc[-1] == 0.0
    peaked = ohlc_from_close(zigzag((0, 100), (52, 130), (59, 120)))
    assert st.days_since_extreme(peaked["High"], 20, "high").iloc[-1] == 7.0
    assert st.days_since_extreme(peaked["Low"], 20, "low").iloc[-1] == 0.0


# ---- causality ------------------------------------------------------------------------

_SERIES_FNS = {
    "swing_levels": lambda b: pd.concat(st.swing_levels(b), axis=1,
                                        keys=["lh", "ph", "ll", "pl"]),
    "swing_structure": st.swing_structure,
    "nr7": st.nr7,
    "inside_day": st.inside_day,
    "tr_compression": st.tr_compression,
    "base_days": st.base_days,
    "gap_counts": lambda b: pd.concat(st.gap_counts(b), axis=1, keys=["up", "down"]),
    "days_since_high": lambda b: st.days_since_extreme(b["High"], 20, "high"),
    "days_since_low": lambda b: st.days_since_extreme(b["Low"], 20, "low"),
}


@pytest.mark.parametrize("name", sorted(_SERIES_FNS))
def test_series_function_is_causal(name, bank):
    assert_no_lookahead(_SERIES_FNS[name], bank["sideways_vol"])


# ---- degradation & engine contract ------------------------------------------------------

def test_short_history_degrades_to_nan():
    tiny = ohlc_from_close(np.full(5, 100.0))
    m = structure_metrics(tiny)
    assert set(m) == {s.key for s in SPECS}
    for key in ("swing_high_price", "nr7", "tr_compression_5_20",
                "base_days", "gap_up_count_20d", "days_since_high_20d"):
        assert math.isnan(m[key]), key


def test_engine_registered_and_contract(bank):
    engine = engine_registry.get("structure")
    assert engine.pillar == Pillar.STRUCTURE and engine.cpu_bound
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    out = engine.compute(ctx, {"A": bank["trend_up"], "B": bank["young_ipo"]})
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    assert out.df.index.name == "symbol"
    for spec in SPECS:
        assert spec.description.strip() and spec.lookback_bars >= 1


def test_engine_memoizes():
    engine = StructureEngine(max_workers=1)
    bars = ohlc_from_close(zigzag((0, 100), (30, 120), (59, 110)))
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    engine.compute(ctx, {"A": bars})
    engine.compute(ctx, {"A": bars.copy()})
    assert engine.cache_info["hits"] == 1 and engine.cache_info["misses"] == 1


def test_golden_pin(bank):
    """Drift detector: the engine's output on the M3 fixture bank, pinned."""
    engine = StructureEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    frame = engine.compute(ctx, bank).df
    pinned = pd.read_parquet(GOLDEN / "structure_golden.parquet")
    assert_frame_equal(frame, pinned)


@pytest.mark.perf
def test_five_thousand_symbols_within_budget():
    import time

    rng = np.random.default_rng(1)
    idx = pd.date_range(end="2026-07-10", periods=560, freq="B", name="Date")
    bars = {}
    for i in range(5000):
        close = np.maximum(100 + rng.normal(0, 1, 560).cumsum(), 1.0)
        bars[f"S{i:04d}"] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + 0.4, "Low": close - 0.4,
             "Close": close, "Volume": 1e6}, index=idx)

    engine = StructureEngine()
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    start = time.perf_counter()
    out = engine.compute(ctx, bars)
    elapsed = time.perf_counter() - start
    assert len(out.df) == 5000 and not out.failures
    assert elapsed < 20.0, f"5k structure sweep took {elapsed:.1f}s (budget 20s)"
    print(f"\n5k-symbol structure sweep: {elapsed:.1f}s "
          f"({elapsed / 5000 * 1000:.2f} ms/symbol effective)")
