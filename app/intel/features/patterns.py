"""Pattern-recognition pillar engine (Milestone 7): classic OHLC patterns
as GRADED, context-gated, causal features.

Design rules:

  * Quality, not booleans. A textbook pattern scores base 0.6, earning
    +0.2 for exceptional geometry (size/tightness) and +0.2 for volume
    participation — so a perfect specimen is 1.0 and downstream scoring
    can weight conviction, and every score decomposes into nameable parts.
  * Context gates. A hammer only means something after a decline, an
    evening star after an advance; context is measured on bars strictly
    BEFORE the pattern (shifted returns), keeping everything causal.
  * Events decay, states don't. Candlestick events fade linearly over
    DECAY_BARS (a hammer 3 bars ago still matters; 10 bars ago it's
    noise). Structural states (tight flag, high-tight zone) report the
    CURRENT bar's truth, undecayed.
  * Warm-up is NaN, never 0. "No pattern" is a claim about the tape; a
    10-bar IPO can't make it. Validity masks propagate NaN until every
    ingredient window exists.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.intel.core.types import Capability, Pillar
from app.intel.features.base import FeatureSpec, PerSymbolBarEngine
from app.intel.features.registry import register_engine

DECAY_BARS = 10        # event patterns fade to 0 over this many bars
BASE_Q = 0.6           # textbook predicate satisfied
BONUS = 0.2            # each of: exceptional geometry / volume participation
CONTEXT_MOVE = 0.02    # ±2% over 5 bars = "a decline/advance worth reversing"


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
# Shared ingredients
# --------------------------------------------------------------------------

def _parts(bars: pd.DataFrame) -> dict[str, pd.Series]:
    """Shared ingredients, computed ONCE per symbol (pattern_metrics
    passes them into every pattern fn — rebuilding them 9x was the
    engine's original perf bug, caught by the 5k budget gate)."""
    o, h, low, c, v = (bars["Open"], bars["High"], bars["Low"],
                       bars["Close"], bars["Volume"])
    body = (c - o).abs()
    rng = (h - low)
    body_top = np.maximum(o, c)
    body_bot = np.minimum(o, c)
    return {
        "o": o, "h": h, "l": low, "c": c, "v": v,
        "body": body,
        "range": rng,
        "body_top": body_top,
        "body_bot": body_bot,
        "upper": h - body_top,
        "lower": body_bot - low,
        "up_bar": c > o,
        "down_bar": c < o,
        # Context on bars strictly before the pattern bar (t-1 .. t-6).
        "ctx_down": c.shift(1).pct_change(5) < -CONTEXT_MOVE,
        "ctx_up": c.shift(1).pct_change(5) > CONTEXT_MOVE,
        "ctx_valid": c.shift(1).pct_change(5).notna(),
        "avg_range14": rng.rolling(14).mean(),
        "vol_avg20": v.rolling(20).mean(),
    }


def _volume_bonus(p) -> pd.Series:
    return ((p["v"] >= 1.2 * p["vol_avg20"]) & p["vol_avg20"].notna()) * BONUS


def _quality(predicate: pd.Series, geometry_bonus: pd.Series,
             volume_bonus: pd.Series, valid: pd.Series) -> pd.Series:
    q = (BASE_Q + geometry_bonus + volume_bonus).where(predicate, 0.0)
    return q.where(valid)


def _decayed(quality: pd.Series, window: int = DECAY_BARS) -> pd.Series:
    """Recency-weighted event strength: max over the last `window` bars of
    quality x (1 - age/window). NaN quality treated as 'no event' for past
    bars, but the CURRENT bar's validity still gates the output."""
    filled = quality.fillna(0.0)
    best = filled.copy()
    for k in range(1, window):
        best = np.maximum(best, filled.shift(k) * (1.0 - k / window))
    return best.where(quality.notna())


# --------------------------------------------------------------------------
# Event patterns (candles) — each returns a same-day quality series
# --------------------------------------------------------------------------

def bull_engulf_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    prev_body = p["body"].shift(1)
    prev_top = p["body_top"].shift(1)
    prev_bot = p["body_bot"].shift(1)
    predicate = (p["up_bar"] & p["down_bar"].shift(1, fill_value=False)
                 & (prev_body > 0)
                 & (p["o"] <= prev_bot) & (p["c"] >= prev_top)
                 & p["ctx_down"])
    geometry = (p["body"] >= 1.5 * prev_body) * BONUS
    valid = p["ctx_valid"] & p["vol_avg20"].notna()
    return _quality(predicate, geometry, _volume_bonus(p), valid)


def bear_engulf_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    prev_body = p["body"].shift(1)
    prev_top = p["body_top"].shift(1)
    prev_bot = p["body_bot"].shift(1)
    predicate = (p["down_bar"] & p["up_bar"].shift(1, fill_value=False)
                 & (prev_body > 0)
                 & (p["c"] <= prev_bot) & (p["o"] >= prev_top)
                 & p["ctx_up"])
    geometry = (p["body"] >= 1.5 * prev_body) * BONUS
    valid = p["ctx_valid"] & p["vol_avg20"].notna()
    return _quality(predicate, geometry, _volume_bonus(p), valid)


def hammer_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    predicate = ((p["range"] > 0) & (p["body"] > 0)
                 & (p["lower"] >= 2.0 * p["body"])
                 & (p["upper"] <= 0.25 * p["range"])
                 & p["ctx_down"])
    geometry = (p["lower"] >= 3.0 * p["body"]) * BONUS
    valid = p["ctx_valid"] & p["vol_avg20"].notna()
    return _quality(predicate, geometry, _volume_bonus(p), valid)


def shooting_star_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    predicate = ((p["range"] > 0) & (p["body"] > 0)
                 & (p["upper"] >= 2.0 * p["body"])
                 & (p["lower"] <= 0.25 * p["range"])
                 & p["ctx_up"])
    geometry = (p["upper"] >= 3.0 * p["body"]) * BONUS
    valid = p["ctx_valid"] & p["vol_avg20"].notna()
    return _quality(predicate, geometry, _volume_bonus(p), valid)


def doji_reversal_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    predicate = ((p["range"] > 0) & (p["body"] <= 0.1 * p["range"])
                 & (p["ctx_down"] | p["ctx_up"]))
    geometry = ((p["range"] >= 1.5 * p["avg_range14"])
                & p["avg_range14"].notna()) * BONUS
    valid = p["ctx_valid"] & p["vol_avg20"].notna() & p["avg_range14"].notna()
    return _quality(predicate, geometry, _volume_bonus(p), valid)


def morning_star_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    body_a, body_b = p["body"].shift(2), p["body"].shift(1)
    a_down = p["down_bar"].shift(2, fill_value=False)
    a_big = (body_a >= 0.5 * p["range"].shift(2)) & (
        p["range"].shift(2) >= p["avg_range14"].shift(2))
    b_small = body_b <= 0.3 * body_a
    mid_a = (p["o"].shift(2) + p["c"].shift(2)) / 2
    c_recovers = p["up_bar"] & (p["c"] > mid_a)
    ctx = p["c"].shift(3).pct_change(5) < -CONTEXT_MOVE       # decline before bar A
    predicate = a_down & a_big & b_small & c_recovers & ctx
    geometry = (p["c"] > p["o"].shift(2)) * BONUS             # full recovery of bar A
    valid = (p["c"].shift(3).pct_change(5).notna()
             & p["vol_avg20"].notna() & p["avg_range14"].shift(2).notna())
    return _quality(predicate, geometry, _volume_bonus(p), valid)


def evening_star_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    p = parts or _parts(bars)
    body_a, body_b = p["body"].shift(2), p["body"].shift(1)
    a_up = p["up_bar"].shift(2, fill_value=False)
    a_big = (body_a >= 0.5 * p["range"].shift(2)) & (
        p["range"].shift(2) >= p["avg_range14"].shift(2))
    b_small = body_b <= 0.3 * body_a
    mid_a = (p["o"].shift(2) + p["c"].shift(2)) / 2
    c_breaks = p["down_bar"] & (p["c"] < mid_a)
    ctx = p["c"].shift(3).pct_change(5) > CONTEXT_MOVE        # advance before bar A
    predicate = a_up & a_big & b_small & c_breaks & ctx
    geometry = (p["c"] < p["o"].shift(2)) * BONUS
    valid = (p["c"].shift(3).pct_change(5).notna()
             & p["vol_avg20"].notna() & p["avg_range14"].shift(2).notna())
    return _quality(predicate, geometry, _volume_bonus(p), valid)


# --------------------------------------------------------------------------
# State patterns — current-bar truth, no decay
# --------------------------------------------------------------------------

def tight_flag_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    """Bull-flag state: a >=15% pole ending within the last ~5 bars, then a
    tight drift near the pole top on contracting volume."""
    p = parts or _parts(bars)
    pole = p["c"].shift(5).pct_change(21) >= 0.15
    span5 = (p["h"].rolling(5).max() - p["l"].rolling(5).min()) / p["c"]
    tight = span5 <= 0.05
    near_top = p["c"] >= 0.95 * p["h"].rolling(21).max()
    predicate = pole & tight & near_top
    vol_contracting = ((p["v"].rolling(5).mean() < p["v"].rolling(63).mean())
                       & p["v"].rolling(63).mean().notna())
    geometry = (span5 <= 0.03) * BONUS
    valid = p["c"].shift(5).pct_change(21).notna() & p["v"].rolling(63).mean().notna()
    return _quality(predicate, geometry, vol_contracting * BONUS, valid)


def near_high_tight_q(bars: pd.DataFrame, parts: dict | None = None) -> pd.Series:
    """High-tight zone: within 5% of the 52-week high with a narrow 20-bar
    box — coiled at the top of its own range, where breakouts start."""
    p = parts or _parts(bars)
    high_252 = p["h"].rolling(252).max()
    proximity = p["c"] >= 0.95 * high_252
    span20 = (p["h"].rolling(20).max() - p["l"].rolling(20).min()) / p["c"]
    predicate = proximity & (span20 <= 0.10)
    geometry = (p["c"] >= 0.98 * high_252) * BONUS
    tightness_bonus = (span20 <= 0.07) * BONUS
    valid = high_252.notna()
    return _quality(predicate, geometry, tightness_bonus, valid)


# --------------------------------------------------------------------------
# Metrics + engine
# --------------------------------------------------------------------------

_EVENTS = {
    "pat_bull_engulf": bull_engulf_q,
    "pat_bear_engulf": bear_engulf_q,
    "pat_hammer": hammer_q,
    "pat_shooting_star": shooting_star_q,
    "pat_doji_reversal": doji_reversal_q,
    "pat_morning_star": morning_star_q,
    "pat_evening_star": evening_star_q,
}
_STATES = {
    "pat_tight_flag": tight_flag_q,
    "pat_near_high_tight": near_high_tight_q,
}


def pattern_metrics(bars: pd.DataFrame) -> dict[str, float]:
    bars = bars.dropna(subset=["Close"])
    parts = _parts(bars)
    m: dict[str, float] = {}
    for key, fn in _EVENTS.items():
        m[key] = _last(_decayed(fn(bars, parts)))
    for key, fn in _STATES.items():
        m[key] = _last(fn(bars, parts))
    return m


def _S(key: str, description: str, lookback: int,
       hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.PATTERNS, description=description,
                       lookback_bars=lookback, requires=Capability.DAILY_BARS,
                       higher_is_better=hib)


_EVENT_LOOKBACK = 20 + DECAY_BARS + 6   # vol avg + decay window + context

SPECS: tuple[FeatureSpec, ...] = (
    _S("pat_bull_engulf",
       "Bullish engulfing after a decline, quality-graded (body dominance, "
       "volume) and decayed over 10 bars — demand overwhelming prior supply",
       _EVENT_LOOKBACK, True),
    _S("pat_bear_engulf",
       "Bearish engulfing after an advance, graded+decayed — supply "
       "overwhelming prior demand", _EVENT_LOOKBACK, False),
    _S("pat_hammer",
       "Hammer after a decline (long lower shadow rejected the flush), "
       "graded+decayed — sellers exhausted intrabar", _EVENT_LOOKBACK, True),
    _S("pat_shooting_star",
       "Shooting star after an advance (long upper shadow rejected the "
       "spike), graded+decayed", _EVENT_LOOKBACK, False),
    _S("pat_doji_reversal",
       "Doji at the end of a >=2% five-bar move, graded+decayed — "
       "indecision where conviction just was (direction-neutral warning)",
       _EVENT_LOOKBACK, None),
    _S("pat_morning_star",
       "Three-bar morning star (big down, pause, recovery past the "
       "midpoint) after a decline, graded+decayed", _EVENT_LOOKBACK + 3, True),
    _S("pat_evening_star",
       "Three-bar evening star after an advance, graded+decayed",
       _EVENT_LOOKBACK + 3, False),
    _S("pat_tight_flag",
       "STATE: >=15% pole then a <=5% five-bar drift near the pole top on "
       "contracting volume — the highest-odds continuation setup", 90, True),
    _S("pat_near_high_tight",
       "STATE: within 5% of the 52-week high inside a <=10% twenty-bar box "
       "— coiled where breakouts begin", 252, True),
)


def _compute_chunk(items: list[tuple[str, pd.DataFrame]], _payload):
    """Picklable worker: [(symbol, bars)] -> (rows, [(symbol, error)])."""
    rows: dict[str, dict[str, float]] = {}
    errors: list[tuple[str, str]] = []
    for symbol, bars in items:
        try:
            rows[symbol] = pattern_metrics(bars)
        except Exception as exc:  # noqa: BLE001 — one bad symbol can't kill a chunk
            errors.append((symbol, f"{type(exc).__name__}: {exc}"))
    return rows, errors


@register_engine
class PatternEngine(PerSymbolBarEngine):
    key = "patterns"
    pillar = Pillar.PATTERNS

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.DAILY_BARS

    def chunk_fn(self):
        return _compute_chunk
