"""Trend-quality & relative-strength pillar engine (Milestone 5).

The technical pillar already measures WHERE price is (returns, MA
distances); this pillar measures HOW WELL it's trending and AGAINST WHOM:

  * Trend quality — R² and annualized slope of a rolling OLS fit on
    log-price. A clean 30%/yr grind and a chaotic one have the same return;
    only one of them is a trend you can size.
  * MA alignment — how much of the price>EMA20>EMA50>EMA100>EMA200 bullish
    stack is in order (0..1). Alignment regimes persist.
  * Relative strength — excess return vs the market benchmark at 1m/6m
    plus RS momentum (is the outperformance itself accelerating). Leaders
    lead before indexes confirm.
  * Sector-relative strength — excess 1m/3m return vs the symbol's own
    sector cohort median, computed cross-sectionally in post_process()
    (outside the per-symbol memo, since the cohort depends on the whole
    sweep). Unknown-sector symbols stay NaN; cohorts under 3 peers are too
    thin to define a median worth trusting.

The rolling OLS is fully vectorized via the shift-invariance of
covariance: cov/corr of y against a GLOBAL position ramp equals cov/corr
against the within-window ramp, so pandas' rolling cov/corr does all the
work — no per-window Python.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.intel.core.types import Capability, Pillar
from app.intel.features.base import (
    FeatureSpec,
    PerSymbolBarEngine,
    SweepContext,
)
from app.intel.features.registry import register_engine
from app.intel.features.ta import TRADING_YEAR, ema

MIN_SECTOR_COHORT = 3


def _last(series) -> float:
    if series is None or len(series) == 0:
        return math.nan
    value = series.iloc[-1]
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


# --------------------------------------------------------------------------
# Causal series functions
# --------------------------------------------------------------------------

def trend_fit(close: pd.Series, window: int):
    """(r2, slope_annual_pct): rolling OLS of log-price on bar position.
    r2 in [0,1] = trend cleanliness; slope annualized to a % return."""
    y = np.log(close.where(close > 0))
    position = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    r2 = y.rolling(window).corr(position) ** 2
    slope = y.rolling(window).cov(position) / position.rolling(window).var()
    slope_annual_pct = (np.exp(slope * TRADING_YEAR) - 1.0) * 100.0
    return r2, slope_annual_pct


def ma_alignment(close: pd.Series) -> pd.Series:
    """Fraction of the bullish stack in order: close>EMA20, EMA20>EMA50,
    EMA50>EMA100, EMA100>EMA200 — 1.0 = fully aligned uptrend, 0.0 = fully
    inverted. NaN until EMA200 exists."""
    e20, e50, e100, e200 = (ema(close, s) for s in (20, 50, 100, 200))
    checks = [(close > e20), (e20 > e50), (e50 > e100), (e100 > e200)]
    score = sum(c.astype(float) for c in checks) / len(checks)
    return score.where(e200.notna())


def excess_return(close: pd.Series, benchmark_close: pd.Series | None,
                  window: int) -> pd.Series:
    """Rolling excess return vs the benchmark, in % points. The benchmark
    is forward-filled onto the symbol's calendar (past values only)."""
    own = close.pct_change(window) * 100.0
    if benchmark_close is None:
        return pd.Series(np.nan, index=close.index)
    bench = benchmark_close.reindex(close.index, method="ffill").pct_change(window) * 100.0
    return own - bench


def rs_momentum(close: pd.Series, benchmark_close: pd.Series | None,
                window: int = 21) -> pd.Series:
    """Change in the rolling excess return over one non-overlapping window:
    positive = the outperformance itself is accelerating."""
    excess = excess_return(close, benchmark_close, window)
    return excess - excess.shift(window)


def up_day_ratio(close: pd.Series, window: int = 63) -> pd.Series:
    """Share of up closes over the window — trend persistence/consistency."""
    return (close.diff() > 0).astype(float).rolling(window, min_periods=window).mean()


# --------------------------------------------------------------------------
# Per-symbol metrics + engine
# --------------------------------------------------------------------------

def trend_metrics(bars: pd.DataFrame,
                  benchmark_close: pd.Series | None) -> dict[str, float]:
    bars = bars.dropna(subset=["Close"])
    close = bars["Close"]
    m: dict[str, float] = {}

    r2_63, slope_63 = trend_fit(close, 63)
    r2_126, slope_126 = trend_fit(close, 126)
    m["trend_r2_63d"] = _last(r2_63)
    m["trend_slope_63d_pct"] = _last(slope_63)
    m["trend_r2_126d"] = _last(r2_126)
    m["trend_slope_126d_pct"] = _last(slope_126)
    m["ma_alignment"] = _last(ma_alignment(close))
    m["rs_1m_pct"] = _last(excess_return(close, benchmark_close, 21))
    m["rs_6m_pct"] = _last(excess_return(close, benchmark_close, 126))
    m["rs_trend_pct"] = _last(rs_momentum(close, benchmark_close, 21))
    m["up_day_ratio_63d"] = _last(up_day_ratio(close, 63))

    # Private working values for the cross-sectional sector pass; dropped
    # by the spec reindex after post_process consumes them.
    m["_ret_21d_pct"] = _last(close.pct_change(21) * 100.0)
    m["_ret_63d_pct"] = _last(close.pct_change(63) * 100.0)
    return m


def _S(key: str, description: str, lookback: int,
       hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.TREND_RS, description=description,
                       lookback_bars=lookback, requires=Capability.DAILY_BARS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("trend_r2_63d",
       "R² of 63-bar log-price OLS fit — how CLEAN the quarter's trend is; "
       "clean trends are sizeable, choppy ones are noise", 63, True),
    _S("trend_slope_63d_pct",
       "Annualized slope of the 63-bar log-price fit, % — regression "
       "momentum, robust to endpoint luck unlike point-to-point returns", 63, True),
    _S("trend_r2_126d",
       "R² of 126-bar log-price fit — half-year trend cleanliness", 126, True),
    _S("trend_slope_126d_pct",
       "Annualized slope of the 126-bar log-price fit, %", 126, True),
    _S("ma_alignment",
       "Bullish MA stack in order (close>E20>E50>E100>E200), 0..1 — "
       "alignment regimes persist and filter countertrend noise", 200, True),
    _S("rs_1m_pct",
       "21-bar return minus benchmark, % pts — short-horizon leadership", 22, True),
    _S("rs_6m_pct",
       "126-bar excess return vs benchmark, % pts — the classic RS "
       "horizon institutional momentum runs on", 127, True),
    _S("rs_trend_pct",
       "Change of the 21-bar excess return over the prior non-overlapping "
       "window — RS acceleration; improving laggards precede rotations", 43, True),
    _S("up_day_ratio_63d",
       "Share of up closes over 63 bars — persistence; 50% is coin-flip, "
       "sustained >55% marks steady accumulation", 64, True),
    _S("sector_rel_1m_pct",
       "21-bar return minus own-sector cohort median (cross-sectional, "
       "cohort >= 3 peers) — strength the sector tide can't explain", 22, True),
    _S("sector_rel_3m_pct",
       "63-bar return minus own-sector cohort median — quarterly "
       "within-sector leadership", 64, True),
)

_SECTOR_RELS = (("sector_rel_1m_pct", "_ret_21d_pct"),
                ("sector_rel_3m_pct", "_ret_63d_pct"))


def _compute_chunk(items: list[tuple[str, pd.DataFrame]],
                   benchmark_close: pd.Series | None):
    """Picklable worker: [(symbol, bars)] -> (rows, [(symbol, error)])."""
    rows: dict[str, dict[str, float]] = {}
    errors: list[tuple[str, str]] = []
    for symbol, bars in items:
        try:
            rows[symbol] = trend_metrics(bars, benchmark_close)
        except Exception as exc:  # noqa: BLE001 — one bad symbol can't kill a chunk
            errors.append((symbol, f"{type(exc).__name__}: {exc}"))
    return rows, errors


@register_engine
class TrendRSEngine(PerSymbolBarEngine):
    key = "trend_rs"
    pillar = Pillar.TREND_RS

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.DAILY_BARS

    def chunk_fn(self):
        return _compute_chunk

    def ctx_payload(self, ctx: SweepContext):
        return ctx.benchmark_close

    def post_process(self, df: pd.DataFrame, ctx: SweepContext) -> pd.DataFrame:
        """Sector-relative columns: each symbol's return minus its sector
        cohort's median, NaN for unknown sectors and thin cohorts."""
        sectors = ctx.sector_by_symbol or {}
        sector = pd.Series({s: (sectors.get(s) or np.nan) for s in df.index},
                           dtype=object)
        for out_key, ret_key in _SECTOR_RELS:
            if ret_key not in df.columns:
                df[out_key] = np.nan
                continue
            returns = df[ret_key]
            grouped = returns.groupby(sector)
            medians = grouped.transform("median")
            cohort = grouped.transform("count")
            df[out_key] = (returns - medians).where(cohort >= MIN_SECTOR_COHORT)
        return df
