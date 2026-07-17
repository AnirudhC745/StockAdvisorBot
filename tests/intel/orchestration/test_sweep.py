"""Milestone 8 sweep gates: end-to-end over a 200-symbol synthetic
universe — all five engines, scoring, PIT persistence (idempotent by day),
config-driven engine toggling, cancellation, report contents."""

import numpy as np
import pandas as pd
import pytest

from app.intel.core.config import load_config
from app.intel.data.pit import PointInTimeStore
from app.intel.features.registry import engine_registry
from app.intel.orchestration.sweep import SweepCancelled, UniverseSweep

N_SYMBOLS = 200
AS_OF = pd.Timestamp("2026-07-10")


@pytest.fixture(scope="module")
def universe():
    rng = np.random.default_rng(42)
    idx = pd.date_range(end="2026-07-10", periods=400, freq="B", name="Date")
    bars = {}
    sectors = {}
    for i in range(N_SYMBOLS):
        close = np.maximum(50 + rng.normal(0, 1, 400).cumsum(), 1.0)
        spread = np.abs(rng.normal(0, 0.5, 400)) + 0.1
        symbol = f"EQ{i:03d}"
        bars[symbol] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + spread, "Low": close - spread,
             "Close": close, "Volume": 1e6 + rng.integers(0, 5e5, 400)}, index=idx)
        sectors[symbol] = f"Sector{i % 8}"
    bench = pd.Series(400 + rng.normal(0, 2, 400).cumsum(), index=idx)
    news = {f"EQ{i:03d}": ([{"symbol": f"EQ{i:03d}", "signal": "BUY",
                             "importance": 80, "confidence": 80,
                             "timestamp": "2026-07-09T14:00:00"}]
                            if i % 3 == 0 else [])
            for i in range(30)}                       # 30 covered, rest absent
    fundamentals = {f"EQ{i:03d}": {"pe": 10.0 + i % 30, "price_to_sales": 2.0,
                                   "market_cap": 1e10, "free_cash_flow": 4e8,
                                   "profit_margin_pct": 5.0 + i % 20,
                                   "roe_pct": 8.0 + i % 25, "debt_to_equity": 50.0,
                                   "revenue_growth_pct": float(i % 40) - 10.0}
                    for i in range(N_SYMBOLS)}        # full coverage
    earnings = {f"EQ{i:03d}": {"next_report": "2026-07-30",
                               "surprises": [{"date": "2026-07-06",
                                              "surprise_pct": 5.0 if i % 2 else -4.0}]}
                for i in range(30)}                    # 30 covered, rest absent
    insider = {f"EQ{i:03d}": {"transactions": [
                   {"date": "2026-07-01", "change": 1000.0, "price": 10.0,
                    "code": "P", "name": f"BUYER{j}"} for j in range(i % 4)]}
               for i in range(30)}                     # 30 covered, rest absent
    chain_side = [{"strike": s, "iv": 0.3, "oi": 100, "bid": 1.0,
                   "ask": 1.2, "volume": 5} for s in (40.0, 45.0, 50.0, 55.0, 60.0)]
    options = {f"EQ{i:03d}": {"expiry": "2026-07-24", "days_to_expiry": 14.0,
                              "calls": chain_side, "puts": chain_side}
               for i in range(30)}                     # 30 covered, rest absent
    sector_etf = {f"Sector{k}": pd.Series(
                      100 + np.linspace(0, k - 3.5, 400), index=idx)
                  for k in range(8)}                   # spread of sector strength
    return (bars, sectors, bench, news, fundamentals, earnings, insider,
            options, sector_etf)


@pytest.fixture
def pit(tmp_path):
    return PointInTimeStore(root=tmp_path / "intel")


def make_sweep(pit=None, overrides=None):
    config = load_config(path=None, overrides=overrides)
    return UniverseSweep(config, pit=pit)


def test_end_to_end_sweep(universe, pit):
    (bars, sectors, bench, news, fundamentals, earnings, insider, options,
     sector_etf) = universe
    progress_msgs = []
    features, cards, report = make_sweep(pit).run(
        bars, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF,
        news_signals=news, fundamentals=fundamentals, earnings=earnings,
        insider=insider, options=options, sector_etf_close=sector_etf,
        progress=lambda d, t, m: progress_msgs.append((d, t, m)))

    # Every registered engine contributed its full spec set.
    expected_cols = sum(len(e.specs()) for e in engine_registry.values())
    assert features.shape == (N_SYMBOLS, expected_cols)
    assert report.symbols_ok == N_SYMBOLS
    assert len(cards) == N_SYMBOLS
    assert set(report.engine_timings) == set(engine_registry.keys())

    # Coverage semantics: covered symbols score the news pillar, absent
    # symbols get a skip stamp — "no coverage", never zero.
    by_symbol = {c.symbol: c for c in cards}
    assert "news" not in by_symbol["EQ000"].skipped_pillars
    assert "news" in by_symbol["EQ199"].skipped_pillars
    assert "earnings" in by_symbol["EQ199"].skipped_pillars
    assert "insider" in by_symbol["EQ199"].skipped_pillars
    assert "fundamentals" not in by_symbol["EQ199"].skipped_pillars
    assert "insider" not in by_symbol["EQ001"].skipped_pillars

    # M12 acceptance: the macro pillar contributes to explanations (sector
    # rotation is scored; weather features ride along contextually).
    assert any(p.name == "macro" for p in by_symbol["EQ000"].pillars)

    # Ranked, explained output: totals are finite, cards render.
    totals = pd.Series({c.symbol: c.total for c in cards})
    assert totals.notna().all()
    assert 0 <= totals.min() <= totals.max() <= 100
    best = max(cards, key=lambda c: c.total)
    assert best.symbol in best.explain()

    # Report contents: memo stats present for the bar engines, progress ran.
    assert all(stats["misses"] > 0 for stats in report.engine_memo.values())
    assert progress_msgs and progress_msgs[-1][2] == "Scoring…"

    # PIT persistence: one features file per engine + composite scores
    # (news covers only the payload symbols).
    for key in engine_registry.keys():
        stored = pit.as_of("features", AS_OF, key=key)
        assert stored is not None
        expected_rows = (30 if key in ("news", "earnings", "insider", "options")
                         else N_SYMBOLS)
        assert len(stored) == expected_rows
    scores = pit.as_of("scores", AS_OF, key="composite")
    assert scores is not None
    assert scores.loc[best.symbol, "intel_score"] == pytest.approx(best.total)


def test_same_day_rerun_is_idempotent(universe, pit):
    bars, sectors, bench, *_ = universe
    sweep = make_sweep(pit)
    sweep.run(bars, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF)
    sweep.run(bars, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF)
    assert pit.dates("scores") == [AS_OF.date()]        # one partition, not two


def test_disabling_an_engine_renormalizes_without_code_changes(universe):
    """The acceptance lever: config kills a pillar, scores stay well-formed."""
    bars, sectors, bench, *_ = universe
    small = dict(list(bars.items())[:40])

    full_features, full_cards, _ = make_sweep().run(
        small, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF)
    cut_features, cut_cards, report = make_sweep(
        overrides={"engines": {"disabled": ["patterns"]}}).run(
        small, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF)

    assert any(c.startswith("pat_") for c in full_features.columns)
    assert not any(c.startswith("pat_") for c in cut_features.columns)
    assert "patterns" not in report.engine_timings

    cut_card = cut_cards[0]
    assert all(p.name != "patterns" for p in cut_card.pillars)
    assert sum(p.weight for p in cut_card.pillars) == pytest.approx(1.0)
    assert pd.Series([c.total for c in cut_cards]).notna().all()


def test_engine_failure_skips_not_aborts(universe):
    bars, sectors, bench, *_ = universe
    small = dict(list(bars.items())[:10])

    class ExplodingEngine:
        key = "exploding"

        def specs(self):
            return ()

        def compute(self, ctx, bars):
            raise RuntimeError("boom")

    engines = tuple(engine_registry.values()) + (ExplodingEngine(),)
    config = load_config(path=None)
    features, cards, report = UniverseSweep(config, engines=engines).run(
        small, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF)
    assert ("exploding", "RuntimeError: boom") in report.skipped_engines
    assert len(cards) == 10                             # everyone else scored


def test_cancellation(universe):
    bars, *_ = universe
    with pytest.raises(SweepCancelled):
        make_sweep().run(dict(list(bars.items())[:5]), as_of=AS_OF,
                         cancel=lambda: True)


def test_empty_universe():
    features, cards, report = make_sweep().run({}, as_of=AS_OF)
    assert features.empty and cards == [] and report.symbols_ok == 0


@pytest.mark.perf
def test_full_sweep_five_thousand_within_budget():
    """M8 acceptance, budget RE-TIGHTENED in M17 (ADR 0017): the shared
    process pool + vectorized scorer brought 5k from ~60s to ~35s, so the
    gate drops from 75s to 50s (measured + ~40% headroom)."""
    import time

    rng = np.random.default_rng(8)
    idx = pd.date_range(end="2026-07-10", periods=560, freq="B", name="Date")
    bars, sectors = {}, {}
    for i in range(5000):
        close = np.maximum(100 + rng.normal(0, 1, 560).cumsum(), 1.0)
        spread = np.abs(rng.normal(0, 0.5, 560)) + 0.1
        symbol = f"S{i:04d}"
        bars[symbol] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + spread, "Low": close - spread,
             "Close": close, "Volume": 1e6 + rng.integers(0, 5e5, 560)}, index=idx)
        sectors[symbol] = f"Sector{i % 11}"
    bench = pd.Series(400 + rng.normal(0, 2, 560).cumsum(), index=idx)

    start = time.perf_counter()
    features, cards, report = make_sweep().run(
        bars, benchmark_close=bench, sector_by_symbol=sectors, as_of=AS_OF)
    elapsed = time.perf_counter() - start
    assert len(cards) == 5000 and report.symbols_ok == 5000
    assert ("news", "no data payload/coverage") in report.skipped_engines
    assert elapsed < 50.0, f"full 5k sweep took {elapsed:.1f}s (budget 50s)"
    print(f"\nfull 5k sweep: {elapsed:.1f}s — " + report.summary())
