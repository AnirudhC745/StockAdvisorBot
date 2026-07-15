"""Milestone 5 gates: scenario oracles for trend quality / alignment / RS /
sector relatives, lookahead harness, memo-vs-sector-map interplay, drift
pin, perf budget."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.core.types import Pillar
from app.intel.features import trend_rs as tr
from app.intel.features.base import SweepContext
from app.intel.features.registry import engine_registry
from app.intel.features.trend_rs import SPECS, TrendRSEngine, trend_metrics
from tests.harness.lookahead import assert_no_lookahead

GOLDEN = Path(__file__).parent / "golden"
CASES = ["trend_up", "trend_down", "sideways_vol", "young_ipo",
         "gappy", "flat_price", "zero_volume", "penny"]


def ohlc(close, start="2024-01-02") -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    idx = pd.date_range(start, periods=len(close), freq="B", name="Date")
    return pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5,
                         "Close": close, "Volume": 1e6}, index=idx)


def exp_growth(n, daily_log_slope, price0=100.0):
    return price0 * np.exp(daily_log_slope * np.arange(n))


@pytest.fixture(scope="module")
def bank():
    return {name: pd.read_parquet(GOLDEN / f"bars_{name}.parquet") for name in CASES}


@pytest.fixture(scope="module")
def bench(bank):
    return pd.read_parquet(GOLDEN / "benchmark.parquet")["Close"]


# ---- trend quality ------------------------------------------------------------------

def test_perfect_exponential_trend_r2_is_one_and_slope_exact():
    bars = ohlc(exp_growth(200, 0.001))                # +0.1% log/day, perfectly clean
    m = trend_metrics(bars, None)
    assert m["trend_r2_63d"] == pytest.approx(1.0, abs=1e-9)
    assert m["trend_r2_126d"] == pytest.approx(1.0, abs=1e-9)
    expected = (math.exp(0.001 * 252) - 1.0) * 100.0   # ~28.68%/yr
    assert m["trend_slope_63d_pct"] == pytest.approx(expected, rel=1e-6)


def test_noise_has_low_r2_and_downtrend_negative_slope():
    rng = np.random.default_rng(7)
    noise = ohlc(100.0 + rng.normal(0, 1.5, 300))       # mean-reverting chop
    assert trend_metrics(noise, None)["trend_r2_63d"] < 0.2

    falling = ohlc(exp_growth(200, -0.002))
    m = trend_metrics(falling, None)
    assert m["trend_slope_63d_pct"] < 0
    assert m["trend_r2_63d"] == pytest.approx(1.0, abs=1e-9)   # clean DOWNtrend is clean


def test_ma_alignment_extremes():
    riser = ohlc(exp_growth(300, 0.002))
    faller = ohlc(exp_growth(300, -0.002))
    assert trend_metrics(riser, None)["ma_alignment"] == 1.0
    assert trend_metrics(faller, None)["ma_alignment"] == 0.0


# ---- relative strength ---------------------------------------------------------------

def test_excess_return_vs_flat_benchmark():
    stock = ohlc(exp_growth(100, 0.001))
    flat_bench = pd.Series(400.0, index=stock.index)
    m = trend_metrics(stock, flat_bench)
    own_21 = (math.exp(0.001 * 21) - 1.0) * 100.0
    assert m["rs_1m_pct"] == pytest.approx(own_21, rel=1e-6)


def test_rs_momentum_detects_acceleration():
    # Flat for 60 bars, then +1%/day: recent 21d excess >> prior 21d excess.
    close = np.concatenate([np.full(60, 100.0), 100.0 * np.exp(0.01 * np.arange(1, 41))])
    stock = ohlc(close)
    flat_bench = pd.Series(400.0, index=stock.index)
    assert trend_metrics(stock, flat_bench)["rs_trend_pct"] > 0

    steady = ohlc(exp_growth(120, 0.005))
    m = trend_metrics(steady, pd.Series(400.0, index=steady.index))
    assert abs(m["rs_trend_pct"]) < 1e-6                # constant slope: no acceleration


def test_no_benchmark_degrades_rs_to_nan():
    m = trend_metrics(ohlc(exp_growth(100, 0.001)), None)
    assert math.isnan(m["rs_1m_pct"]) and math.isnan(m["rs_6m_pct"])
    assert not math.isnan(m["trend_r2_63d"])            # trend features unaffected


def test_up_day_ratio():
    monotonic = ohlc(np.linspace(100, 150, 100))
    assert trend_metrics(monotonic, None)["up_day_ratio_63d"] == 1.0
    sawtooth = ohlc(100 + np.tile([0.0, 1.0], 50))      # strict alternation
    assert trend_metrics(sawtooth, None)["up_day_ratio_63d"] == pytest.approx(0.5, abs=0.02)


# ---- sector relatives (cross-sectional post-pass) --------------------------------------

def _universe_with_returns(ret_21d: dict[str, float], n=80):
    """Symbols whose last-21-bar return is exactly the given %."""
    out = {}
    for symbol, pct in ret_21d.items():
        flat = np.full(n - 21, 100.0)
        ramp = 100.0 * np.linspace(1.0, 1.0 + pct / 100.0, 22)[1:]
        out[symbol] = ohlc(np.concatenate([flat, ramp]))
    return out


def test_sector_relative_median_and_unknown_bucket():
    bars = _universe_with_returns(
        {"T1": 10.0, "T2": 20.0, "T3": 30.0,            # Tech: median 20
         "F1": 5.0, "F2": 7.0,                          # Fin: cohort of 2 -> too thin
         "U1": 50.0})                                   # unknown sector
    sectors = {"T1": "Tech", "T2": "Tech", "T3": "Tech",
               "F1": "Fin", "F2": "Fin"}                # U1 absent on purpose
    engine = TrendRSEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"),
                       sector_by_symbol=sectors)
    df = engine.compute(ctx, bars).df

    assert df.loc["T1", "sector_rel_1m_pct"] == pytest.approx(-10.0, abs=0.05)
    assert df.loc["T2", "sector_rel_1m_pct"] == pytest.approx(0.0, abs=0.05)
    assert df.loc["T3", "sector_rel_1m_pct"] == pytest.approx(10.0, abs=0.05)
    assert math.isnan(df.loc["F1", "sector_rel_1m_pct"])   # cohort < 3
    assert math.isnan(df.loc["U1", "sector_rel_1m_pct"])   # unknown bucket
    assert "_ret_21d_pct" not in df.columns                # working column dropped


def test_sector_pass_reruns_on_memo_hits():
    """The per-symbol memo must never freeze sector relatives: same bars,
    different sector map -> different sector_rel values."""
    bars = _universe_with_returns({"A": 10.0, "B": 20.0, "C": 30.0})
    engine = TrendRSEngine(max_workers=1)
    as_of = pd.Timestamp("2026-07-10")

    one_sector = SweepContext(as_of=as_of,
                              sector_by_symbol={"A": "X", "B": "X", "C": "X"})
    first = engine.compute(one_sector, bars).df
    assert first.loc["A", "sector_rel_1m_pct"] == pytest.approx(-10.0, abs=0.05)

    no_sectors = SweepContext(as_of=as_of, sector_by_symbol=None)
    second = engine.compute(no_sectors, bars).df
    assert engine.memo_hits == 3                        # per-symbol rows served from memo
    assert math.isnan(second.loc["A", "sector_rel_1m_pct"])  # ...but sector pass reran


# ---- causality -----------------------------------------------------------------------

def _series_fns(bench):
    return {
        "trend_fit_63": lambda b: pd.concat(tr.trend_fit(b["Close"], 63), axis=1,
                                            keys=["r2", "slope"]),
        "ma_alignment": lambda b: tr.ma_alignment(b["Close"]),
        "excess_return_21": lambda b: tr.excess_return(b["Close"], bench, 21),
        "rs_momentum": lambda b: tr.rs_momentum(b["Close"], bench, 21),
        "up_day_ratio": lambda b: tr.up_day_ratio(b["Close"], 63),
    }


@pytest.mark.parametrize("name", sorted(_series_fns(None)))
def test_series_function_is_causal(name, bank, bench):
    assert_no_lookahead(_series_fns(bench)[name], bank["sideways_vol"],
                        min_history=140)


# ---- degradation & contract -------------------------------------------------------------

def test_short_history_degrades_to_nan(bench):
    m = trend_metrics(ohlc(np.full(10, 100.0)), bench)
    public = [k for k in m if not k.startswith("_")]
    assert all(math.isnan(m[k]) for k in public)


def test_engine_contract(bank, bench):
    engine = engine_registry.get("trend_rs")
    assert engine.pillar == Pillar.TREND_RS and engine.cpu_bound
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)
    out = engine.compute(ctx, {"A": bank["trend_up"]})
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    for spec in SPECS:
        assert spec.description.strip() and spec.lookback_bars >= 1


def test_golden_pin(bank, bench):
    engine = TrendRSEngine(max_workers=1)
    sectors = {"trend_up": "Tech", "trend_down": "Tech", "sideways_vol": "Tech",
               "gappy": "Energy", "flat_price": "Energy", "zero_volume": "Energy",
               "penny": "Energy"}                        # young_ipo: unknown
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench,
                       sector_by_symbol=sectors)
    frame = engine.compute(ctx, bank).df
    pinned = pd.read_parquet(GOLDEN / "trend_rs_golden.parquet")
    assert_frame_equal(frame, pinned)


@pytest.mark.perf
def test_five_thousand_symbols_within_budget(bench):
    import time

    rng = np.random.default_rng(2)
    idx = pd.date_range(end="2026-07-10", periods=560, freq="B", name="Date")
    sectors = {}
    bars = {}
    for i in range(5000):
        close = np.maximum(100 + rng.normal(0, 1, 560).cumsum(), 1.0)
        symbol = f"S{i:04d}"
        bars[symbol] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + 0.4, "Low": close - 0.4,
             "Close": close, "Volume": 1e6}, index=idx)
        sectors[symbol] = f"Sector{i % 11}"

    engine = TrendRSEngine()
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench,
                       sector_by_symbol=sectors)
    start = time.perf_counter()
    out = engine.compute(ctx, bars)
    elapsed = time.perf_counter() - start
    assert len(out.df) == 5000 and not out.failures
    assert out.df["sector_rel_1m_pct"].notna().sum() > 4900
    assert elapsed < 20.0, f"5k trend_rs sweep took {elapsed:.1f}s (budget 20s)"
    print(f"\n5k-symbol trend_rs sweep: {elapsed:.1f}s "
          f"({elapsed / 5000 * 1000:.2f} ms/symbol effective)")
