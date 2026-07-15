"""Milestone 3 gates: the extraction changed NOTHING (golden equivalence),
every primitive is causal (lookahead harness), and the engine contract
(specs, float32, memoization, failure records, perf budget) holds."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.intel.core.types import Capability, Pillar
from app.intel.data.cache import bars_fingerprint
from app.intel.features import ta
from app.intel.features.base import SweepContext
from app.intel.features.registry import all_specs, engine_registry
from app.intel.features.technical import (
    SPECS,
    TechnicalEngine,
    _numeric_row,
    snapshot,
)
from tests.harness.lookahead import assert_no_lookahead

GOLDEN = Path(__file__).parent / "golden"
CASES = ["trend_up", "trend_down", "sideways_vol", "young_ipo",
         "gappy", "flat_price", "zero_volume", "penny"]


@pytest.fixture(scope="module")
def bank():
    return {name: pd.read_parquet(GOLDEN / f"bars_{name}.parquet") for name in CASES}


@pytest.fixture(scope="module")
def bench():
    return pd.read_parquet(GOLDEN / "benchmark.parquet")["Close"]


@pytest.fixture(scope="module")
def golden():
    return pd.read_parquet(GOLDEN / "golden_snapshots.parquet")


def _values_equal(a, b) -> bool:
    """NaN-aware exact equality across float/bool/str/None."""
    a_missing = a is None or (isinstance(a, float) and math.isnan(a))
    b_missing = b is None or (isinstance(b, float) and math.isnan(b))
    if a_missing or b_missing:
        return a_missing and b_missing
    return a == b


# ---- golden equivalence: the move changed nothing --------------------------------

def test_legacy_snapshot_matches_golden_exactly(bank, bench, golden):
    """app.screener.indicators.snapshot (now a shim over the moved code) must
    reproduce the pre-move goldens bit-for-bit — floats compared EXACTLY."""
    from app.screener import indicators as legacy

    for case, bars in bank.items():
        result = legacy.snapshot(bars, benchmark_close=bench)
        expected = golden.loc[case].to_dict()
        assert set(result) == set(expected), f"{case}: column set drifted"
        mismatches = {k: (result[k], expected[k]) for k in expected
                      if not _values_equal(result[k], expected[k])}
        assert not mismatches, f"{case}: {mismatches}"


def test_engine_frame_matches_golden(bank, bench, golden):
    """The engine's float32 frame must equal the goldens within float32
    precision, with bools as 0/1 and the cloud re-encoded."""
    engine = TechnicalEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)
    frame = engine.compute(ctx, bank).df

    cloud_pos = {"above": 1.0, "inside": 0.0, "below": -1.0}
    for case in CASES:
        expected = golden.loc[case]
        for spec in SPECS:
            got = float(frame.loc[case, spec.key])
            if spec.key == "ichimoku_cloud_pos":
                want = cloud_pos.get(expected["ichimoku_cloud"], math.nan)
            else:
                raw = expected[spec.key]
                want = (math.nan if raw is None
                        else float(raw) if not isinstance(raw, (bool, np.bool_))
                        else 1.0 if raw else 0.0)
            if math.isnan(want):
                assert math.isnan(got), f"{case}.{spec.key}: {got} != NaN"
            else:
                assert got == pytest.approx(want, rel=1e-5), f"{case}.{spec.key}"


# ---- causality: every primitive passes the lookahead gate --------------------------

_PRIMITIVES = {
    "sma20": lambda b: ta.sma(b["Close"], 20),
    "ema21": lambda b: ta.ema(b["Close"], 21),
    "rsi14": lambda b: ta.rsi(b["Close"], 14),
    "macd": lambda b: pd.concat(ta.macd(b["Close"]), axis=1, keys=["line", "sig", "hist"]),
    "true_range": ta.true_range,
    "atr14": lambda b: ta.atr(b, 14),
    "adx14": lambda b: ta.adx(b, 14),
    "cci20": lambda b: ta.cci(b, 20),
    "williams_r": lambda b: ta.williams_r(b, 14),
    "stochastic": lambda b: pd.concat(ta.stochastic(b), axis=1, keys=["k", "d"]),
    "obv": ta.obv,
    "rolling_vwap": lambda b: ta.rolling_vwap(b, 20),
    "bollinger": lambda b: pd.concat(ta.bollinger(b["Close"]), axis=1, keys=["up", "mid", "low"]),
    "keltner": lambda b: pd.concat(ta.keltner(b), axis=1, keys=["up", "mid", "low"]),
    "donchian": lambda b: pd.concat(ta.donchian(b), axis=1, keys=["hi", "lo"]),
    "ichimoku": lambda b: pd.concat(ta.ichimoku(b), axis=1, keys=["tenkan", "kijun", "senkou_a", "senkou_b"]),
}


@pytest.mark.parametrize("name", sorted(_PRIMITIVES))
def test_primitive_is_causal(name, bank):
    assert_no_lookahead(_PRIMITIVES[name], bank["sideways_vol"])


# ---- engine contract ------------------------------------------------------------

def test_engine_registered_with_unique_specs():
    engine = engine_registry.get("technical")
    assert engine.pillar == Pillar.TECHNICAL and engine.cpu_bound
    assert Capability.DAILY_BARS in engine.requires()
    keys = [s.key for s in engine.specs()]
    assert len(keys) == len(set(keys))
    assert set(all_specs()) >= set(keys)


def test_every_column_has_a_documented_spec(bank, bench):
    engine = TechnicalEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)
    frame = engine.compute(ctx, {"X": bank["trend_up"]}).df
    specs = {s.key: s for s in SPECS}
    assert list(frame.columns) == list(specs)
    for spec in specs.values():
        assert spec.description.strip(), f"{spec.key}: empty description"
        assert spec.lookback_bars >= 1, f"{spec.key}: lookback"


def test_frame_is_float32_indexed_by_symbol(bank, bench):
    engine = TechnicalEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)
    frame = engine.compute(ctx, {"A": bank["trend_up"], "B": bank["penny"]}).df
    assert frame.index.name == "symbol"
    assert list(frame.index) == ["A", "B"]
    assert all(dtype == np.float32 for dtype in frame.dtypes)


def test_memoization_hits_on_identical_bars_and_misses_on_change(bank, bench):
    engine = TechnicalEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)

    engine.compute(ctx, {"A": bank["trend_up"]})
    assert engine.cache_info == {"hits": 0, "misses": 1, "size": 1}

    first = engine.compute(ctx, {"A": bank["trend_up"].copy()}).df  # same content
    assert engine.memo_hits == 1 and engine.memo_misses == 1

    changed = bank["trend_up"].copy()
    changed.iloc[-1, changed.columns.get_loc("Close")] += 0.5       # today's bar ticked
    second = engine.compute(ctx, {"A": changed}).df
    assert engine.memo_misses == 2
    assert first.loc["A", "price"] != second.loc["A", "price"]


def test_memo_key_includes_benchmark(bank, bench):
    engine = TechnicalEngine(max_workers=1)
    bars = {"A": bank["trend_up"]}
    engine.compute(SweepContext(pd.Timestamp("2026-07-10"), bench), bars)
    engine.compute(SweepContext(pd.Timestamp("2026-07-10"), bench * 1.5), bars)
    assert engine.memo_misses == 2                    # different benchmark = recompute


def test_per_symbol_failure_becomes_record_not_crash(bank, bench):
    engine = TechnicalEngine(max_workers=1)
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)
    broken = pd.DataFrame({"NotClose": [1.0]})        # missing OHLCV entirely
    out = engine.compute(ctx, {"GOOD": bank["trend_up"], "BAD": broken})
    assert list(out.df.index) == ["GOOD"]
    assert len(out.failures) == 1
    record = out.failures[0]
    assert record.symbol == "BAD" and record.engine == "technical"
    assert record.kind == "compute_error"


def test_empty_universe(bench):
    engine = TechnicalEngine(max_workers=1)
    out = engine.compute(SweepContext(pd.Timestamp("2026-07-10"), bench), {})
    assert out.df.empty and list(out.df.columns) == [s.key for s in SPECS]


def test_numeric_row_covers_every_spec(bank, bench):
    row = _numeric_row(snapshot(bank["trend_up"], bench))
    assert set(row) == {s.key for s in SPECS}
    assert all(isinstance(v, float) for v in row.values())


def test_legacy_data_module_delegates():
    import app.data as data

    assert data.sma is ta.sma
    assert data.rsi is ta.rsi


# ---- fingerprint sanity for the memo key ------------------------------------------

def test_fingerprint_distinguishes_series_content(bench):
    assert bars_fingerprint(bench) != bars_fingerprint(bench * 1.5)
    assert bars_fingerprint(bench) == bars_fingerprint(bench.copy())


# ---- perf budget -----------------------------------------------------------------

@pytest.mark.perf
def test_five_thousand_symbols_within_budget(bench):
    """M3 acceptance: 5k symbols x 560 bars through the engine in <= 20 s
    (cold memo, process pool engaged)."""
    import time

    rng = np.random.default_rng(0)
    idx = pd.date_range(end="2026-07-10", periods=560, freq="B", name="Date")
    base = rng.normal(0, 1, (5000, 560)).cumsum(axis=1) + 100.0
    bars = {}
    for i in range(5000):
        close = np.maximum(base[i], 1.0)
        bars[f"S{i:04d}"] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + 0.4, "Low": close - 0.4,
             "Close": close, "Volume": 1e6}, index=idx)

    engine = TechnicalEngine()                        # auto workers
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"), benchmark_close=bench)
    start = time.perf_counter()
    out = engine.compute(ctx, bars)
    elapsed = time.perf_counter() - start
    assert len(out.df) == 5000 and not out.failures
    assert elapsed < 20.0, f"5k sweep took {elapsed:.1f}s (budget 20s)"
    print(f"\n5k-symbol technical sweep: {elapsed:.1f}s "
          f"({elapsed / 5000 * 1000:.2f} ms/symbol effective)")
