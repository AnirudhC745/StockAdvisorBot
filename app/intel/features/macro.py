"""Macro & sector-rotation pillar engine (Milestone 12).

Three ingredient families, all free:
  * Sector rotation — SPDR sector-ETF closes (ctx.sector_etf_close, fetched
    orchestration-side: one batched bars call behind a 12h TTL cache) vs the
    SPY benchmark, broadcast to symbols through sector membership.
  * Universe breadth — % of the swept universe above its own 50/200-day
    SMAs, computed from the bars ALREADY in hand (zero new data cost).
  * Risk regime — SPY trend state and realized-vol proxy from the benchmark
    series the sweep already carries.

Scoring stance: the three sector-rotation features are scored (sector
momentum is a real cross-sectional signal — symbols in rotating-in sectors
deserve credit); breadth and regime are CONTEXTUAL (they are the weather,
identical for every symbol on a given day — a cross-sectional z-score over
a constant is meaningless, and the scorer's winsorized-z quietly yields
NaN there, which is correct).

PIT discipline: every series — benchmark, sector ETFs, symbol bars — is
truncated to as_of INSIDE this engine, so a historical sweep cannot see a
single bar of its future even if callers pass longer series.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from app.intel.core.types import Capability, Pillar
from app.intel.data.cache import TTLCache
from app.intel.data.providers.budget import RateBudget
from app.intel.features.base import (
    FeatureEngine,
    FeatureFrame,
    FeatureSpec,
    SweepContext,
)
from app.intel.features.registry import register_engine

RS_FAST_BARS = 21          # ~1 trading month
RS_SLOW_BARS = 63          # ~3 trading months
BREADTH_FAST = 50
BREADTH_SLOW = 200
VOL_BARS = 20
TRADING_DAYS_PER_YEAR = 252.0
SECTOR_ETF_TTL_SECONDS = 12 * 3600.0
#: Enough history for the 63-bar RS window with slack.
SECTOR_ETF_PERIOD = "1y"

#: yfinance profile sector names -> SPDR sector ETF proxies.
SECTOR_ETFS: dict[str, str] = {
    "Technology": "XLK",
    "Financial Services": "XLF",
    "Healthcare": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Cyclical": "XLY",
    "Consumer Defensive": "XLP",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}


def _naive(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def _truncate(series: pd.Series | None, as_of: pd.Timestamp) -> pd.Series | None:
    """The engine-side PIT gate: nothing after as_of exists."""
    if series is None or series.empty:
        return None
    if series.index.tz is not None:
        series = pd.Series(series.to_numpy(), index=series.index.tz_localize(None))
    out = series.loc[:_naive(as_of)].dropna()
    return out if not out.empty else None


def _window_return_pct(series: pd.Series, bars: int) -> float:
    if len(series) <= bars:
        return math.nan
    past = float(series.iloc[-1 - bars])
    last = float(series.iloc[-1])
    if past <= 0:
        return math.nan
    return (last / past - 1.0) * 100.0


# ---- ingredient functions (each independently testable) -----------------------------

def sector_rs(etf_close: pd.Series | None, bench_close: pd.Series | None,
              as_of: pd.Timestamp, bars: int) -> float:
    """Sector ETF window return minus benchmark window return, pct points."""
    etf = _truncate(etf_close, as_of)
    bench = _truncate(bench_close, as_of)
    if etf is None or bench is None:
        return math.nan
    r_etf = _window_return_pct(etf, bars)
    r_bench = _window_return_pct(bench, bars)
    if math.isnan(r_etf) or math.isnan(r_bench):
        return math.nan
    return r_etf - r_bench


def rotation_ranks(rs_by_sector: Mapping[str, float]) -> dict[str, float]:
    """Cross-sector rank of blended RS, 0..1 (1 = strongest). Sectors whose
    RS is NaN stay NaN — never ranked on invented strength."""
    valid = {s: v for s, v in rs_by_sector.items() if math.isfinite(v)}
    if len(valid) < 2:
        return {s: math.nan for s in rs_by_sector}
    ordered = sorted(valid, key=valid.__getitem__)
    denom = float(len(ordered) - 1)
    ranks = {s: i / denom for i, s in enumerate(ordered)}
    return {s: ranks.get(s, math.nan) for s in rs_by_sector}


def breadth_above_sma(bars: Mapping[str, pd.DataFrame], as_of: pd.Timestamp,
                      window: int) -> float:
    """Fraction of the universe trading above its `window`-day SMA at as_of.
    Symbols without enough history are excluded from the DENOMINATOR — thin
    history is not 'below trend'."""
    above = 0
    eligible = 0
    cutoff = _naive(as_of)
    for frame in bars.values():
        close = frame.get("Close")
        if close is None:
            continue
        close = _truncate(close, cutoff)
        if close is None or len(close) < window:
            continue
        values = close.to_numpy(dtype=float)
        eligible += 1
        if values[-1] > values[-window:].mean():
            above += 1
    return above / eligible if eligible else math.nan


def spy_trend_state(bench_close: pd.Series | None, as_of: pd.Timestamp) -> float:
    """+1 risk-on (close > SMA50 > SMA200), -1 risk-off (close < SMA50 <
    SMA200), 0 mixed/chop. NaN without 200 bars — never guessed."""
    bench = _truncate(bench_close, as_of)
    if bench is None or len(bench) < BREADTH_SLOW:
        return math.nan
    values = bench.to_numpy(dtype=float)
    last = values[-1]
    sma_fast = values[-BREADTH_FAST:].mean()
    sma_slow = values[-BREADTH_SLOW:].mean()
    if last > sma_fast > sma_slow:
        return 1.0
    if last < sma_fast < sma_slow:
        return -1.0
    return 0.0


def spy_realized_vol_pct(bench_close: pd.Series | None,
                         as_of: pd.Timestamp) -> float:
    """Annualized stdev of the last VOL_BARS daily log returns, in %."""
    bench = _truncate(bench_close, as_of)
    if bench is None or len(bench) < VOL_BARS + 1:
        return math.nan
    values = bench.to_numpy(dtype=float)[-(VOL_BARS + 1):]
    if (values <= 0).any():
        return math.nan
    rets = np.diff(np.log(values))
    return float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)


# ---- specs -------------------------------------------------------------------------

def _S(key: str, description: str, hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.MACRO, description=description,
                       lookback_bars=BREADTH_SLOW, requires=Capability.DAILY_BARS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("macro_sector_rs_1m",
       f"Symbol's sector ETF {RS_FAST_BARS}-bar return minus SPY's, pct pts "
       "— is the sector rotating in?", True),
    _S("macro_sector_rs_3m",
       f"Sector ETF {RS_SLOW_BARS}-bar return minus SPY's, pct pts", True),
    _S("macro_sector_rotation_rank",
       "Sector's cross-sector rank of blended 1m/3m RS, 0..1 (1 = "
       "strongest sector today)", True),
    _S("macro_breadth_above_50dma",
       "Fraction of the swept universe above its 50-day SMA (market "
       "weather — contextual, identical for every symbol)"),
    _S("macro_breadth_above_200dma",
       "Fraction of the swept universe above its 200-day SMA"),
    _S("macro_spy_trend_state",
       "SPY regime: +1 close>SMA50>SMA200, -1 inverted, 0 mixed"),
    _S("macro_spy_vol_20d_pct",
       f"SPY {VOL_BARS}-day realized volatility, annualized %"),
)

_SPEC_KEYS = [spec.key for spec in SPECS]
_SECTOR_KEYS = ("macro_sector_rs_1m", "macro_sector_rs_3m",
                "macro_sector_rotation_rank")


@register_engine
class MacroEngine(FeatureEngine):
    """Cross-sectional by nature: ingredients are computed ONCE per sweep
    (per sector / per market), then broadcast to symbol rows. No memoization
    needed — the whole pass is a handful of window means."""

    key = "macro"
    pillar = Pillar.MACRO
    cpu_bound = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        if not bars:
            return self.empty_frame(ctx)
        as_of = ctx.as_of

        market = {
            "macro_breadth_above_50dma": breadth_above_sma(bars, as_of,
                                                           BREADTH_FAST),
            "macro_breadth_above_200dma": breadth_above_sma(bars, as_of,
                                                            BREADTH_SLOW),
            "macro_spy_trend_state": spy_trend_state(ctx.benchmark_close, as_of),
            "macro_spy_vol_20d_pct": spy_realized_vol_pct(ctx.benchmark_close,
                                                          as_of),
        }

        etf_close = ctx.sector_etf_close or {}
        rs_fast = {s: sector_rs(c, ctx.benchmark_close, as_of, RS_FAST_BARS)
                   for s, c in etf_close.items()}
        rs_slow = {s: sector_rs(c, ctx.benchmark_close, as_of, RS_SLOW_BARS)
                   for s, c in etf_close.items()}
        blended = {s: (rs_fast[s] + rs_slow[s]) / 2.0
                   if math.isfinite(rs_fast[s]) and math.isfinite(rs_slow[s])
                   else math.nan
                   for s in etf_close}
        ranks = rotation_ranks(blended)

        sectors = ctx.sector_by_symbol or {}
        nan = math.nan
        rows = {}
        for symbol in bars:
            sector = sectors.get(symbol) or ""
            rows[symbol] = {
                "macro_sector_rs_1m": rs_fast.get(sector, nan),
                "macro_sector_rs_3m": rs_slow.get(sector, nan),
                "macro_sector_rotation_rank": ranks.get(sector, nan),
                **market,
            }

        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(columns=_SPEC_KEYS).astype("float32")
        df.index.name = "symbol"
        return FeatureFrame(df=df, as_of=as_of, engine_key=self.key)


# --------------------------------------------------------------------------
# Payload builder (orchestration side: ONE batched bars call, 12h TTL)
# --------------------------------------------------------------------------

def fetch_sector_etf_payload(provider, cache: TTLCache | None = None,
                             budget: RateBudget | None = None,
                             ) -> dict[str, pd.Series]:
    """{sector name: ETF close series} for every SPDR proxy the provider
    returns. One batched fetch_bars call; missing ETFs are simply absent
    (their sectors' features stay NaN — never faked)."""
    if cache is not None:
        hit = cache.get("macro", "sector_etf_close",
                        ttl_seconds=SECTOR_ETF_TTL_SECONDS)
        if hit is not None:
            return hit
    if budget is not None and not budget.try_acquire():
        return {}
    try:
        frames = provider.fetch_bars(sorted(set(SECTOR_ETFS.values())),
                                     period=SECTOR_ETF_PERIOD)
    except Exception:  # noqa: BLE001 — macro is an enhancement, never a blocker
        return {}
    by_ticker = {ticker: frame["Close"].dropna()
                 for ticker, frame in frames.items()
                 if frame is not None and "Close" in frame}
    payload = {sector: by_ticker[ticker]
               for sector, ticker in SECTOR_ETFS.items()
               if ticker in by_ticker and not by_ticker[ticker].empty}
    if cache is not None and payload:
        cache.put("macro", "sector_etf_close", payload)
    return payload
