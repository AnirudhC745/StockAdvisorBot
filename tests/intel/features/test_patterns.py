"""Milestone 7 gates: constructed-bar oracles hitting exact quality grades,
context gates, decay arithmetic, state patterns, causality, drift pin,
perf."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.core.types import Pillar
from app.intel.features import patterns as pat
from app.intel.features.base import SweepContext
from app.intel.features.registry import engine_registry
from app.intel.features.patterns import SPECS, PatternEngine, pattern_metrics
from tests.harness.lookahead import assert_no_lookahead

GOLDEN = Path(__file__).parent / "golden"
CASES = ["trend_up", "trend_down", "sideways_vol", "young_ipo",
         "gappy", "flat_price", "zero_volume", "penny"]


def quiet_tape(n=60, price=100.0, volume=1e6) -> pd.DataFrame:
    """Featureless, contextless drift: tiny up bars, flat volume."""
    idx = pd.date_range("2024-01-02", periods=n, freq="B", name="Date")
    close = price + np.arange(n) * 0.01                # +0.01/bar: ~0.05% per 5 bars
    return pd.DataFrame({"Open": close - 0.05, "High": close + 0.3,
                         "Low": close - 0.3, "Close": close,
                         "Volume": np.full(n, volume)}, index=idx)


def set_bar(bars, i, o, h, low, c, v=None):
    bars.iloc[i, bars.columns.get_loc("Open")] = o
    bars.iloc[i, bars.columns.get_loc("High")] = h
    bars.iloc[i, bars.columns.get_loc("Low")] = low
    bars.iloc[i, bars.columns.get_loc("Close")] = c
    if v is not None:
        bars.iloc[i, bars.columns.get_loc("Volume")] = v


def with_decline(bars, end_i, pct=0.04):
    """Impose a decline over the 5 bars ending at end_i (context window for
    a pattern at end_i + 1)."""
    n = 6
    start = end_i - n + 1
    path = np.linspace(100.0, 100.0 * (1 - pct), n)
    for k, i in enumerate(range(start, end_i + 1)):
        set_bar(bars, i, path[k] + 0.05, path[k] + 0.3, path[k] - 0.3, path[k])
    return bars


def with_advance(bars, end_i, pct=0.04):
    n = 6
    start = end_i - n + 1
    path = np.linspace(100.0, 100.0 * (1 + pct), n)
    for k, i in enumerate(range(start, end_i + 1)):
        set_bar(bars, i, path[k] - 0.05, path[k] + 0.3, path[k] - 0.3, path[k])
    return bars


@pytest.fixture(scope="module")
def bank():
    return {name: pd.read_parquet(GOLDEN / f"bars_{name}.parquet") for name in CASES}


# ---- event patterns: exact grades ---------------------------------------------------

def test_perfect_hammer_scores_one_and_decays():
    bars = with_decline(quiet_tape(65), end_i=49)
    # Bar 50: body 0.3 at the top, lower shadow 1.7 (>3x body), upper 0.1,
    # on 2x volume -> 0.6 + 0.2 + 0.2 = 1.0.
    set_bar(bars, 50, 96.2, 96.6, 94.5, 96.5, v=2e6)
    q = pat.hammer_q(bars)
    assert q.iloc[50] == pytest.approx(1.0)

    at_event = pattern_metrics(bars.iloc[:51])
    assert at_event["pat_hammer"] == pytest.approx(1.0)
    three_later = pattern_metrics(bars.iloc[:54])       # age 3 of 10
    assert three_later["pat_hammer"] == pytest.approx(0.7)
    gone = pattern_metrics(bars.iloc[:61])              # age 10 -> expired
    assert gone["pat_hammer"] == 0.0


def test_hammer_without_decline_context_is_zero():
    bars = quiet_tape(60)                               # no decline anywhere
    set_bar(bars, 50, 100.7, 101.1, 99.0, 101.0, v=2e6)
    assert pat.hammer_q(bars).iloc[50] == 0.0


def test_textbook_hammer_without_bonuses_scores_base():
    bars = with_decline(quiet_tape(60), end_i=49)
    # Lower shadow 2.5x body (>=2x but <3x), normal volume -> 0.6 exactly.
    set_bar(bars, 50, 96.0, 96.5, 94.75, 96.4, v=1e6)   # body .4, lower 1.0? no:
    # body = |96.4-96.0| = 0.4; lower = min(o,c)-low = 96.0-94.75 = 1.25 (>=2x=0.8, <3x=1.2? 1.25>1.2!)
    set_bar(bars, 50, 96.0, 96.5, 95.1, 96.4, v=1e6)    # lower=0.9: >=0.8, <1.2
    q = pat.hammer_q(bars)
    assert q.iloc[50] == pytest.approx(0.6)


def test_bull_engulf_grades_and_context():
    bars = with_decline(quiet_tape(60), end_i=49)
    set_bar(bars, 50, 96.0, 96.3, 95.4, 95.5, v=1e6)    # down bar, body 0.5
    set_bar(bars, 51, 95.3, 96.9, 95.2, 96.8, v=2e6)    # engulfs, body 1.5 = 3x, heavy vol
    q = pat.bull_engulf_q(bars)
    assert q.iloc[51] == pytest.approx(1.0)

    advance = with_advance(quiet_tape(60), end_i=49)    # wrong context
    set_bar(advance, 50, 104.2, 104.5, 103.6, 103.7, v=1e6)
    set_bar(advance, 51, 103.5, 105.1, 103.4, 105.0, v=2e6)
    assert pat.bull_engulf_q(advance).iloc[51] == 0.0


def test_bear_engulf_and_shooting_star_fire_after_advance():
    bars = with_advance(quiet_tape(60), end_i=49)
    set_bar(bars, 50, 104.0, 104.6, 103.9, 104.5, v=1e6)   # up bar
    set_bar(bars, 51, 104.7, 104.8, 103.2, 103.3, v=2e6)   # engulfing down bar
    assert pat.bear_engulf_q(bars).iloc[51] == pytest.approx(1.0)

    star = with_advance(quiet_tape(60), end_i=49)
    set_bar(star, 50, 104.1, 106.5, 104.0, 104.4, v=2e6)   # upper 2.1 = 7x body 0.3
    assert pat.shooting_star_q(star).iloc[50] == pytest.approx(1.0)


def test_doji_needs_a_move_to_reverse():
    bars = with_advance(quiet_tape(60), end_i=49)
    set_bar(bars, 50, 104.0, 105.0, 103.0, 104.05, v=1e6)  # body .05 <= 10% of range 2
    q = pat.doji_reversal_q(bars)
    assert q.iloc[50] >= 0.6
    calm = quiet_tape(60)
    set_bar(calm, 50, 100.0, 101.0, 99.0, 100.05, v=1e6)
    assert pat.doji_reversal_q(calm).iloc[50] == 0.0        # no move, no meaning


def test_morning_star_triple():
    bars = with_decline(quiet_tape(60), end_i=49, pct=0.05)
    set_bar(bars, 50, 95.0, 95.1, 93.4, 93.5, v=1e6)     # A: big down (body 1.5)
    set_bar(bars, 51, 93.4, 93.7, 93.1, 93.3, v=1e6)     # B: small pause (body .1)
    set_bar(bars, 52, 93.5, 95.6, 93.4, 95.5, v=2e6)     # C: closes above A's open
    q = pat.morning_star_q(bars)
    assert q.iloc[52] == pytest.approx(1.0)

    no_recovery = bars.copy()
    set_bar(no_recovery, 52, 93.5, 94.2, 93.3, 94.1, v=2e6)  # C: below A's midpoint
    assert pat.morning_star_q(no_recovery).iloc[52] == 0.0


def test_evening_star_triple():
    bars = with_advance(quiet_tape(60), end_i=49, pct=0.05)
    set_bar(bars, 50, 105.0, 106.7, 104.9, 106.5, v=1e6)  # A: big up
    set_bar(bars, 51, 106.6, 106.9, 106.4, 106.7, v=1e6)  # B: pause
    set_bar(bars, 52, 106.5, 106.6, 104.3, 104.4, v=2e6)  # C: closes below A's open
    assert pat.evening_star_q(bars).iloc[52] == pytest.approx(1.0)


# ---- state patterns -------------------------------------------------------------------

def _flag_tape(span_pct=0.02, flag_volume=5e5):
    """+20% pole over 21 bars, then a 5-bar drift of the given span."""
    n = 90
    idx = pd.date_range("2024-01-02", periods=n, freq="B", name="Date")
    close = np.full(n, 100.0)
    close[60:81] = np.linspace(100, 120, 21)             # the pole
    close[81:] = 119.0
    volume = np.full(n, 1e6)
    volume[81:] = flag_volume                            # contraction
    bars = pd.DataFrame({"Open": close - 0.1, "High": close + 0.2,
                         "Low": close - 0.2, "Close": close,
                         "Volume": volume}, index=idx)
    half_span = 119.0 * span_pct / 2
    for i in range(85, 90):                              # the 5-bar flag window
        set_bar(bars, i, 119.0, 119.0 + half_span, 119.0 - half_span, 119.0)
    return bars


def test_tight_flag_fires_with_full_quality():
    m = pattern_metrics(_flag_tape(span_pct=0.02, flag_volume=5e5))
    assert m["pat_tight_flag"] == pytest.approx(1.0)     # tight + dry volume


def test_loose_or_heavy_flag_downgrades():
    loose = pattern_metrics(_flag_tape(span_pct=0.045, flag_volume=5e5))
    assert loose["pat_tight_flag"] == pytest.approx(0.8)  # tight bonus lost
    no_pole = pattern_metrics(quiet_tape(90))
    assert no_pole["pat_tight_flag"] == 0.0


def test_near_high_tight_zone():
    n = 300
    idx = pd.date_range("2024-01-02", periods=n, freq="B", name="Date")
    close = np.linspace(100, 200, n)                     # grind to the highs
    close[-20:] = 199.0                                  # tight box at the top
    bars = pd.DataFrame({"Open": close - 0.2, "High": close + 0.5,
                         "Low": close - 0.5, "Close": close,
                         "Volume": 1e6}, index=idx)
    m = pattern_metrics(bars)
    assert m["pat_near_high_tight"] == pytest.approx(1.0)  # <2% off high, <7% box

    faded = bars.copy()
    faded.iloc[-1, faded.columns.get_loc("Close")] = 175.0  # 12.5% off the high
    assert pattern_metrics(faded)["pat_near_high_tight"] == 0.0


# ---- causality ------------------------------------------------------------------------

_ALL_FNS = {**pat._EVENTS, **pat._STATES,
            "decayed_hammer": lambda b: pat._decayed(pat.hammer_q(b))}


@pytest.mark.parametrize("name", sorted(_ALL_FNS))
def test_series_function_is_causal(name, bank):
    assert_no_lookahead(_ALL_FNS[name], bank["sideways_vol"], min_history=260)


# ---- degradation & contract --------------------------------------------------------------

def test_short_history_is_nan_not_zero():
    m = pattern_metrics(quiet_tape(8))
    assert all(math.isnan(v) for v in m.values()), \
        "'no pattern' is a claim an 8-bar IPO cannot make"


def test_engine_contract(bank):
    engine = engine_registry.get("patterns")
    assert engine.pillar == Pillar.PATTERNS and engine.cpu_bound
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    out = engine.compute(ctx, {"A": bank["trend_up"], "B": bank["young_ipo"]})
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    assert math.isnan(out.df.loc["B", "pat_near_high_tight"])   # 40 bars < 252
    for spec in SPECS:
        assert spec.description.strip() and spec.lookback_bars >= 1


def test_golden_pin(bank):
    engine = PatternEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    frame = engine.compute(ctx, bank).df
    pinned = pd.read_parquet(GOLDEN / "patterns_golden.parquet")
    assert_frame_equal(frame, pinned)


@pytest.mark.perf
def test_five_thousand_symbols_within_budget():
    import time

    rng = np.random.default_rng(4)
    idx = pd.date_range(end="2026-07-10", periods=560, freq="B", name="Date")
    bars = {}
    for i in range(5000):
        close = np.maximum(100 + rng.normal(0, 1, 560).cumsum(), 1.0)
        spread = np.abs(rng.normal(0, 0.6, 560)) + 0.1
        bars[f"S{i:04d}"] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + spread, "Low": close - spread,
             "Close": close, "Volume": 1e6 + rng.integers(0, 5e5, 560)}, index=idx)

    engine = PatternEngine()
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    start = time.perf_counter()
    out = engine.compute(ctx, bars)
    elapsed = time.perf_counter() - start
    assert len(out.df) == 5000 and not out.failures
    assert elapsed < 20.0, f"5k patterns sweep took {elapsed:.1f}s (budget 20s)"
    print(f"\n5k-symbol patterns sweep: {elapsed:.1f}s "
          f"({elapsed / 5000 * 1000:.2f} ms/symbol effective)")
