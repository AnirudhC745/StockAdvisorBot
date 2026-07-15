"""Market-structure pillar engine (Milestone 4): price geometry the
classic oscillators don't see — confirmed swing pivots, distance to real
support/resistance, range compression that precedes expansion, gap
behavior, and how fresh the current strength/weakness is.

Causality is the whole game here. A fractal swing high at bar i is only
KNOWABLE k bars later (its right shoulder must close first), so every
swing-derived series marks the pivot's level at bar i+k and forward-fills —
at bar t you see the most recent pivot *confirmed by* t, exactly what a
trader replaying the tape would have known. The lookahead harness enforces
this mechanically on every series below.

Feature rationale (economic, one line each) lives on the specs.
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
from app.intel.features.ta import sma, true_range

SWING_K = 3            # fractal shoulders: pivot needs K higher/lower bars each side
GAP_THRESHOLD_PCT = 2.0
BASE_BAND_PCT = 5.0    # "basing" = close within ±5% of SMA20


def _last(series) -> float:
    if series is None or len(series) == 0:
        return math.nan
    value = series.iloc[-1]
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _pct(numer: float, denom: float) -> float:
    if not (math.isfinite(numer) and math.isfinite(denom)) or denom == 0:
        return math.nan
    return (numer / denom - 1.0) * 100.0


# --------------------------------------------------------------------------
# Causal series functions
# --------------------------------------------------------------------------

def _pivot_marks(series: pd.Series, k: int, mode: str) -> pd.Series:
    """Sparse series: the pivot LEVEL placed at its confirmation bar (i+k),
    NaN elsewhere. The centered rolling extreme identifies the candidate at
    bar i using bars i-k..i+k; shifting by +k moves the mark to the first
    bar where all of that window is in the past — which is what makes every
    consumer of this function causal."""
    window = 2 * k + 1
    extreme = (series.rolling(window, center=True, min_periods=window).max()
               if mode == "high" else
               series.rolling(window, center=True, min_periods=window).min())
    marks = series.where(series == extreme)
    return marks.shift(k)


def swing_levels(bars: pd.DataFrame, k: int = SWING_K):
    """(last_high, prev_high, last_low, prev_low) — at each bar, the most
    recent and second-most-recent CONFIRMED swing levels known by that bar."""
    idx = bars.index

    def last_and_prev(marks: pd.Series):
        sparse = marks.dropna()
        last = marks.ffill()
        prev = sparse.shift(1).reindex(idx).ffill()
        return last, prev

    high_marks = _pivot_marks(bars["High"], k, "high")
    low_marks = _pivot_marks(bars["Low"], k, "low")
    last_high, prev_high = last_and_prev(high_marks)
    last_low, prev_low = last_and_prev(low_marks)
    return last_high, prev_high, last_low, prev_low


def swing_structure(bars: pd.DataFrame, k: int = SWING_K) -> pd.Series:
    """+1 = higher high AND higher low (uptrend structure), -1 = lower high
    AND lower low, 0 = mixed; NaN until two confirmed swings per side."""
    last_high, prev_high, last_low, prev_low = swing_levels(bars, k)
    known = last_high.notna() & prev_high.notna() & last_low.notna() & prev_low.notna()
    up = (last_high > prev_high) & (last_low > prev_low)
    down = (last_high < prev_high) & (last_low < prev_low)
    out = pd.Series(np.where(up, 1.0, np.where(down, -1.0, 0.0)), index=bars.index)
    return out.where(known)


def nr7(bars: pd.DataFrame) -> pd.Series:
    """1 when today's true range is STRICTLY narrower than each of the six
    prior ranges (Crabel NR7). Strict, not <=: on a constant-range tape a
    tie-tolerant definition would flag every single bar."""
    tr = true_range(bars)
    prior_min = tr.shift(1).rolling(6, min_periods=6).min()
    out = (tr < prior_min).astype(float)
    return out.where(prior_min.notna())


def inside_day(bars: pd.DataFrame) -> pd.Series:
    """1 when today's whole range sits inside yesterday's."""
    inside = (bars["High"] <= bars["High"].shift(1)) & (bars["Low"] >= bars["Low"].shift(1))
    out = inside.astype(float)
    out.iloc[:1] = np.nan
    return out


def tr_compression(bars: pd.DataFrame, fast: int = 5, slow: int = 20) -> pd.Series:
    """Avg true range (5) / avg true range (20): <1 = range contracting."""
    tr = true_range(bars)
    return tr.rolling(fast).mean() / tr.rolling(slow).mean()


def base_days(bars: pd.DataFrame, window: int = 20,
              band_pct: float = BASE_BAND_PCT) -> pd.Series:
    """Consecutive bars the close has stayed within ±band% of SMA(window) —
    the length of the current base/consolidation."""
    mean = sma(bars["Close"], window)
    inside = ((bars["Close"] / mean - 1.0).abs() <= band_pct / 100.0)
    inside = inside.fillna(False)
    streak_group = (~inside).cumsum()
    streak = inside.groupby(streak_group).cumsum().astype(float)
    return streak.where(mean.notna())


def gap_counts(bars: pd.DataFrame, window: int = 20,
               threshold_pct: float = GAP_THRESHOLD_PCT):
    """(ups, downs): count of >threshold% opening gaps in the last `window`
    bars."""
    gap_pct = (bars["Open"] / bars["Close"].shift(1) - 1.0) * 100.0
    ups = (gap_pct > threshold_pct).astype(float).rolling(window, min_periods=window).sum()
    downs = (gap_pct < -threshold_pct).astype(float).rolling(window, min_periods=window).sum()
    return ups, downs


def days_since_extreme(series: pd.Series, window: int = 20, mode: str = "high") -> pd.Series:
    """Bars since the highest high (or lowest low) within the trailing
    window: 0 = the extreme is today."""
    fn = np.argmax if mode == "high" else np.argmin
    return series.rolling(window, min_periods=window).apply(
        lambda w: len(w) - 1 - fn(w), raw=True)


# --------------------------------------------------------------------------
# Per-symbol metrics + engine
# --------------------------------------------------------------------------

def structure_metrics(bars: pd.DataFrame) -> dict[str, float]:
    bars = bars.dropna(subset=["Close"])
    m: dict[str, float] = {}
    price = _last(bars["Close"])

    last_high, _ph, last_low, _pl = swing_levels(bars)
    m["swing_high_price"] = _last(last_high)
    m["swing_low_price"] = _last(last_low)
    m["dist_swing_high_pct"] = _pct(price, m["swing_high_price"])
    m["dist_swing_low_pct"] = _pct(price, m["swing_low_price"])
    m["swing_structure"] = _last(swing_structure(bars))

    m["nr7"] = _last(nr7(bars))
    m["inside_day"] = _last(inside_day(bars))
    m["tr_compression_5_20"] = _last(tr_compression(bars))
    m["base_days"] = _last(base_days(bars))

    ups, downs = gap_counts(bars)
    m["gap_up_count_20d"] = _last(ups)
    m["gap_down_count_20d"] = _last(downs)

    m["days_since_high_20d"] = _last(days_since_extreme(bars["High"], 20, "high"))
    m["days_since_low_20d"] = _last(days_since_extreme(bars["Low"], 20, "low"))
    return m


def _S(key: str, description: str, lookback: int,
       hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.STRUCTURE, description=description,
                       lookback_bars=lookback, requires=Capability.DAILY_BARS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("swing_high_price",
       "Most recent confirmed fractal swing high (k=3) — the nearest real "
       "resistance a breakout must clear", 2 * SWING_K + 1),
    _S("swing_low_price",
       "Most recent confirmed fractal swing low — the support level risk "
       "is measured against", 2 * SWING_K + 1),
    _S("dist_swing_high_pct",
       "Price vs last swing high, % (positive = trading above resistance, "
       "i.e. breakout in progress)", 2 * SWING_K + 1, True),
    _S("dist_swing_low_pct",
       "Price vs last swing low, % (cushion above support; negative = "
       "support already broken)", 2 * SWING_K + 1, True),
    _S("swing_structure",
       "Trend structure from confirmed pivots: +1 higher-highs+higher-lows, "
       "-1 lower-highs+lower-lows, 0 mixed", 4 * SWING_K + 2, True),
    _S("nr7",
       "Narrowest true range of the last 7 bars (0/1) — compression that "
       "statistically precedes range expansion", 8),
    _S("inside_day",
       "Today's range inside yesterday's (0/1) — one-bar equilibrium, "
       "often a springboard bar", 2),
    _S("tr_compression_5_20",
       "5-day / 20-day average true range: <1 = volatility contracting "
       "(coiling), >1 = expanding", 21),
    _S("base_days",
       "Consecutive bars the close has held within ±5% of SMA20 — longer "
       "tight bases fuel stronger breakouts", 21),
    _S("gap_up_count_20d",
       f"Opening gaps > {GAP_THRESHOLD_PCT:g}% in 20 bars — repeated urgent "
       "buying (news/accumulation)", 21, True),
    _S("gap_down_count_20d",
       f"Opening gaps < -{GAP_THRESHOLD_PCT:g}% in 20 bars — repeated "
       "urgent selling", 21, False),
    _S("days_since_high_20d",
       "Bars since the 20-day high was set (0 = today) — freshness of "
       "strength; stale highs decay", 20, False),
    _S("days_since_low_20d",
       "Bars since the 20-day low was set — distance in time from the last "
       "flush", 20, True),
)

_SPEC_KEYS = [spec.key for spec in SPECS]


def _compute_chunk(items: list[tuple[str, pd.DataFrame]], _payload):
    """Picklable worker: [(symbol, bars)] -> (rows, [(symbol, error)])."""
    rows: dict[str, dict[str, float]] = {}
    errors: list[tuple[str, str]] = []
    for symbol, bars in items:
        try:
            rows[symbol] = structure_metrics(bars)
        except Exception as exc:  # noqa: BLE001 — one bad symbol can't kill a chunk
            errors.append((symbol, f"{type(exc).__name__}: {exc}"))
    return rows, errors


@register_engine
class StructureEngine(PerSymbolBarEngine):
    key = "structure"
    pillar = Pillar.STRUCTURE

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.DAILY_BARS

    def chunk_fn(self):
        return _compute_chunk
