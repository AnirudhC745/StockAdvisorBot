"""Milestone 15 gates: the intel score-threshold strategy (edge triggers,
staleness, attribution), legacy cost reproduction + the liquidity model,
PIT/reconstructed score history with provenance, no-look-ahead truncation
extended to score inputs, and the purged walk-forward harness."""

import math

import numpy as np
import pandas as pd
import pytest

from app.backtest.config import COST_LIQUIDITY, INTEL, BacktestConfig
from app.backtest.costs import (
    liquidity_bucket,
    make_slippage_fn,
    trailing_adv,
)
from app.backtest.engine import run_backtest
from app.backtest.signals import build_symbol_signals, firing_reasons
from app.backtest.walkforward import run_walk_forward
from app.intel.data.pit import PointInTimeStore

IDX = pd.date_range("2026-01-01", periods=120, freq="B")


def make_bars(closes, volume=1e6):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({"Open": closes, "High": closes + 0.5,
                         "Low": closes - 0.5, "Close": closes,
                         "Volume": volume}, index=IDX[:len(closes)])


def intel_cfg(**overrides):
    defaults = dict(symbols=["EQA"], benchmark="",
                    buy_strategies=[INTEL], sell_strategies=[INTEL],
                    slippage_pct=0.0, commission=0.0,
                    starting_capital=10_000.0, sizing_mode="all")
    defaults.update(overrides)
    return BacktestConfig(**defaults)


# ---- intel signal semantics ---------------------------------------------------------

def score_series(points: dict[int, float]) -> pd.Series:
    return pd.Series({IDX[i]: v for i, v in points.items()})


def test_intel_edge_triggers_and_hysteresis():
    bars = make_bars(np.full(120, 100.0))
    cfg = intel_cfg()
    scores = score_series({10: 85.0, 11: 84.0, 30: 65.0, 50: 90.0})
    sig = build_symbol_signals("EQA", bars, cfg, intel_scores=scores)

    buys = list(sig.buy[INTEL][sig.buy[INTEL]].index)
    sells = list(sig.sell[INTEL][sig.sell[INTEL]].index)
    assert buys == [IDX[10], IDX[50]], \
        "entry fires on the CROSSING, not every day above threshold"
    assert sells == [IDX[30]]

    reasons = firing_reasons(sig, [INTEL], IDX[10], "buy", cfg)
    assert reasons == ["Intel score 85.0 crossed ≥ 80"]
    assert firing_reasons(sig, [INTEL], IDX[30], "sell", cfg) == \
        ["Intel score 65.0 fell ≤ 70"]


def test_intel_scores_go_stale():
    bars = make_bars(np.full(120, 100.0))
    cfg = intel_cfg(intel_max_stale_days=3)
    scores = score_series({10: 85.0})
    sig = build_symbol_signals("EQA", bars, cfg, intel_scores=scores)
    aligned = sig.intel_score
    assert aligned.loc[IDX[13]] == 85.0                 # within the limit
    assert math.isnan(aligned.loc[IDX[14]]), "day 4 after the score: stale"
    assert not sig.buy[INTEL].loc[IDX[15]:].any(), \
        "a stale score can never trigger a fresh entry"


def test_intel_end_to_end_trade():
    closes = np.linspace(100, 110, 120)
    bars = make_bars(closes)
    cfg = intel_cfg()
    scores = score_series({20: 85.0, 60: 60.0})
    sig = build_symbol_signals("EQA", bars, cfg, intel_scores=scores)
    result = run_backtest(cfg, {"EQA": sig}, record_replay=False)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_date == IDX[21], "signal day 20 -> next-open fill"
    assert trade.exit_date == IDX[61]
    assert "Intel score 85.0" in trade.buy_reasons[0]
    assert trade.pnl > 0


def test_no_scores_never_fires():
    bars = make_bars(np.full(120, 100.0))
    sig = build_symbol_signals("EQA", bars, intel_cfg(), intel_scores=None)
    assert not sig.buy[INTEL].any() and not sig.sell[INTEL].any()


# ---- no-look-ahead extended to score inputs ------------------------------------------

def test_truncation_invariance_of_score_inputs():
    """Cutting bars AND scores after day D must not change any decision at
    or before D — the M1 lookahead discipline extended to score inputs."""
    closes = np.linspace(100, 120, 120)
    cfg = intel_cfg()
    scores = score_series({20: 85.0, 60: 60.0, 100: 95.0})

    full = build_symbol_signals("EQA", make_bars(closes), cfg,
                                intel_scores=scores)
    d = 80
    cut = build_symbol_signals("EQA", make_bars(closes[:d]), cfg,
                               intel_scores=scores[scores.index <= IDX[d - 1]])
    pd.testing.assert_series_equal(full.buy[INTEL].iloc[:d],
                                   cut.buy[INTEL])
    pd.testing.assert_series_equal(full.sell[INTEL].iloc[:d],
                                   cut.sell[INTEL])


# ---- costs: legacy reproduction + liquidity buckets ----------------------------------

def test_fixed_model_reproduces_legacy_fills():
    closes = np.linspace(100, 110, 120)
    cfg = intel_cfg(slippage_pct=0.5)
    scores = score_series({20: 85.0, 60: 60.0})
    sig = build_symbol_signals("EQA", make_bars(closes), cfg,
                               intel_scores=scores)
    result = run_backtest(cfg, {"EQA": sig}, record_replay=False)
    trade = result.trades[0]
    open_21 = float(sig.bars.loc[IDX[21], "Open"])
    open_61 = float(sig.bars.loc[IDX[61], "Open"])
    assert trade.entry_price == pytest.approx(open_21 * 1.005), \
        "cost_model='fixed' must reproduce the legacy scalar formula exactly"
    assert trade.exit_price == pytest.approx(open_61 * 0.995)


def test_liquidity_bucket_oracle():
    assert liquidity_bucket(60e6) == ("large", 5.0)
    assert liquidity_bucket(10e6) == ("mid", 15.0)
    assert liquidity_bucket(1e6) == ("small", 40.0)
    assert liquidity_bucket(1e5) == ("micro", 80.0)
    assert liquidity_bucket(float("nan")) == ("micro", 80.0)
    assert liquidity_bucket(None) == ("micro", 80.0)


def test_trailing_adv_is_causal():
    bars = make_bars(np.full(120, 100.0), volume=1e4)
    bars.loc[IDX[50], "Volume"] = 1e9           # a volume spike on day 50
    adv = trailing_adv(bars)
    assert adv.loc[IDX[50]] == pytest.approx(100.0 * 1e4), \
        "day 50's fill cost must NOT see day 50's own volume (shift 1)"
    assert adv.loc[IDX[51]] > adv.loc[IDX[50]], "the spike shows up next day"


def test_liquidity_model_prices_thin_names_worse():
    closes = np.full(120, 100.0)
    cfg = intel_cfg(symbols=["THICK", "THIN"], cost_model=COST_LIQUIDITY,
                    max_positions=2, sizing_mode="pct", sizing_value=40.0)
    scores = score_series({20: 85.0, 60: 60.0})
    signals = {
        "THICK": build_symbol_signals("THICK", make_bars(closes, volume=1e7),
                                      cfg, intel_scores=scores),   # $1B/day
        "THIN": build_symbol_signals("THIN", make_bars(closes, volume=50),
                                     cfg, intel_scores=scores),    # $5k/day
    }
    result = run_backtest(cfg, signals, record_replay=False)
    by_symbol = {t.symbol: t for t in result.trades}
    assert by_symbol["THICK"].entry_price == pytest.approx(100.0 * 1.0005)
    assert by_symbol["THIN"].entry_price == pytest.approx(100.0 * 1.008)
    assert by_symbol["THIN"].pnl < by_symbol["THICK"].pnl


# ---- score history: PIT + flagged reconstruction --------------------------------------

def test_pit_and_reconstructed_history_with_provenance(tmp_path):
    from app.backtest.intel_scores import build_score_history

    pit = PointInTimeStore(tmp_path / "intel")
    for d, score in ((IDX[100], 82.0), (IDX[105], 77.0)):
        frame = pd.DataFrame({"intel_score": [score], "intel_score_unclipped":
                              [score]}, index=pd.Index(["EQA"], name="symbol"))
        pit.append(frame, dataset="scores", as_of=d, key="composite")

    rng = np.random.default_rng(5)
    closes = np.maximum(100 + rng.normal(0, 1, 120).cumsum(), 1.0)
    bars = {"EQA": make_bars(closes)}

    merged, provenance = build_score_history(
        pit, bars, reconstruct_dates=[IDX[90], IDX[100]])
    series = merged["EQA"]

    assert series.loc[IDX[100]] == pytest.approx(82.0), \
        "the REAL PIT score wins over reconstruction on the same date"
    assert IDX[90] in series.index, "pre-PIT date reconstructed"
    assert provenance["pit_dates"] == 2
    assert provenance["reconstructed_dates"] == 1, "overlap not re-counted"
    assert "bar-derived pillars only" in provenance["note"]


# ---- walk-forward harness -------------------------------------------------------------

def test_walk_forward_folds_are_disjoint_and_chronological():
    closes = np.linspace(100, 120, 120)
    cfg = intel_cfg()
    scores = score_series({i: (90.0 if (i // 10) % 2 == 0 else 60.0)
                           for i in range(5, 115, 5)})
    sig = build_symbol_signals("EQA", make_bars(closes), cfg,
                               intel_scores=scores)
    folds = run_walk_forward(cfg, {"EQA": sig}, n_splits=2, horizon_bars=5)

    assert len(folds) == 2
    assert folds[0]["end"] < folds[1]["start"], "windows must be disjoint"
    for fold in folds:
        result = fold["result"]
        assert result.daily.index.min() >= pd.Timestamp(fold["start"])
        assert result.daily.index.max() <= pd.Timestamp(fold["end"])
