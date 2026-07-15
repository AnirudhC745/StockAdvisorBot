"""Volume pillar engine (Milestone 6): participation — the tape's answer to
"who actually showed up".

Price features say what happened; volume features say how many dollars
agreed. The pillar's job is to separate moves institutions funded from
moves they didn't:

  * Relative-volume ladder (5d/20d vs 63d) — sustained participation
    shifts, immune to single-day spike noise (today's spike is already the
    technical pillar's rel_volume).
  * Up-volume share & Chaikin flow — WHERE the volume traded: into
    strength or into weakness, close-location weighted.
  * Accumulation / distribution day counts — the IBD-style tally of
    heavy-volume up days vs heavy-volume down days.
  * Breakout volume confirmation — a breakout without volume is a trap
    hypothesis; this feature says which kind the latest one was.
  * 20-day average dollar volume — the liquidity number position sizing
    actually cares about.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.intel.core.types import Capability, Pillar
from app.intel.features.base import FeatureSpec, PerSymbolBarEngine
from app.intel.features.registry import register_engine
from app.intel.features.ta import accumulation_distribution, chaikin_money_flow

BIG_VOLUME_MULT = 1.5      # "heavy volume" = >= 1.5x the 63d average
BREAKOUT_MEMORY = 10       # a breakout's confirm flag persists this many bars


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

def relative_volume(volume: pd.Series, fast: int, slow: int = 63) -> pd.Series:
    """fast-day average volume / slow-day average volume."""
    slow_avg = volume.rolling(slow).mean().replace(0, np.nan)
    return volume.rolling(fast).mean() / slow_avg


def up_volume_share(bars: pd.DataFrame, window: int = 20) -> pd.Series:
    """Share of window volume that traded on up-close days, 0..1 (0.5 =
    balanced). Bounded by construction — no ratio blow-ups on one-sided
    tapes."""
    up = bars["Close"].diff() > 0
    up_vol = bars["Volume"].where(up, 0.0).rolling(window, min_periods=window).sum()
    total = bars["Volume"].rolling(window, min_periods=window).sum().replace(0, np.nan)
    return up_vol / total


def ad_line_slope(bars: pd.DataFrame, window: int = 20) -> pd.Series:
    """A/D line change over the window, scaled by the window's total volume
    (x100): +100 = every share traded closed at its bar's high."""
    ad = accumulation_distribution(bars)
    vol = bars["Volume"].rolling(window).sum().replace(0, np.nan)
    return (ad - ad.shift(window)) / vol * 100.0


def big_volume_days(bars: pd.DataFrame, direction: str, window: int = 20,
                    mult: float = BIG_VOLUME_MULT) -> pd.Series:
    """Count of heavy-volume up days ("accumulation") or down days
    ("distribution") in the window. Heavy = volume >= mult x 63d average
    as known on that day."""
    avg = bars["Volume"].rolling(63).mean()
    heavy = bars["Volume"] >= mult * avg
    change = bars["Close"].diff()
    directional = heavy & ((change > 0) if direction == "up" else (change < 0))
    counted = directional.astype(float).rolling(window, min_periods=window).sum()
    return counted.where(avg.notna())


def breakout_volume_confirm(bars: pd.DataFrame, channel: int = 20,
                            memory: int = BREAKOUT_MEMORY,
                            mult: float = BIG_VOLUME_MULT) -> pd.Series:
    """For the most recent 20-day-high breakout within the last `memory`
    bars: 1.0 if it happened on heavy volume, 0.0 if not, NaN if there was
    no breakout that recently. Confirmed breakouts follow through;
    volumeless ones revert — this flag says which kind the latest was."""
    prior_high = bars["High"].rolling(channel).max().shift(1)
    breakout = bars["Close"] > prior_high
    rel_vol = bars["Volume"] / bars["Volume"].rolling(63).mean().replace(0, np.nan)
    confirm_on_day = (rel_vol >= mult).astype(float).where(breakout & rel_vol.notna())
    return confirm_on_day.ffill(limit=memory - 1)


# --------------------------------------------------------------------------
# Per-symbol metrics + engine
# --------------------------------------------------------------------------

def volume_metrics(bars: pd.DataFrame) -> dict[str, float]:
    bars = bars.dropna(subset=["Close"])
    volume = bars["Volume"]
    m: dict[str, float] = {}

    m["rel_volume_5d"] = _last(relative_volume(volume, 5))
    m["rel_volume_20d"] = _last(relative_volume(volume, 20))
    m["up_volume_share_20d"] = _last(up_volume_share(bars))
    m["ad_line_slope_20d"] = _last(ad_line_slope(bars))
    m["cmf_20"] = _last(chaikin_money_flow(bars, 20))
    m["avg_dollar_volume_20d"] = _last(
        (bars["Close"] * volume).rolling(20, min_periods=20).mean())
    m["accum_days_20d"] = _last(big_volume_days(bars, "up"))
    m["dist_days_20d"] = _last(big_volume_days(bars, "down"))
    m["breakout_volume_confirm"] = _last(breakout_volume_confirm(bars))
    return m


def _S(key: str, description: str, lookback: int,
       hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.VOLUME, description=description,
                       lookback_bars=lookback, requires=Capability.DAILY_BARS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("rel_volume_5d",
       "5-day avg volume vs 63-day — a week of elevated participation, "
       "not a one-print spike", 68, True),
    _S("rel_volume_20d",
       "20-day avg volume vs 63-day — a durable regime shift in interest", 83, True),
    _S("up_volume_share_20d",
       "Share of 20-day volume on up-close days (0.5 = balanced) — whether "
       "size is buying strength or selling it", 21, True),
    _S("ad_line_slope_20d",
       "Chaikin A/D change over 20 bars scaled by that volume (x100) — "
       "intrabar accumulation: closes near highs on real volume", 21, True),
    _S("cmf_20",
       "Chaikin Money Flow, -1..+1 — volume-weighted close location; "
       "sustained positive = quiet institutional building", 20, True),
    _S("avg_dollar_volume_20d",
       "20-day average of close x volume — the liquidity figure sizing "
       "and slippage models actually use", 20, True),
    _S("accum_days_20d",
       f"Up days on >= {BIG_VOLUME_MULT}x average volume in 20 bars — "
       "institutional footprints (IBD accumulation days)", 83, True),
    _S("dist_days_20d",
       f"Down days on >= {BIG_VOLUME_MULT}x average volume in 20 bars — "
       "distribution days; clusters precede breakdowns", 83, False),
    _S("breakout_volume_confirm",
       "Latest 20d-high breakout within 10 bars: 1 = on heavy volume "
       "(confirmed), 0 = volumeless (suspect), NaN = no recent breakout", 84, True),
)


def _compute_chunk(items: list[tuple[str, pd.DataFrame]], _payload):
    """Picklable worker: [(symbol, bars)] -> (rows, [(symbol, error)])."""
    rows: dict[str, dict[str, float]] = {}
    errors: list[tuple[str, str]] = []
    for symbol, bars in items:
        try:
            rows[symbol] = volume_metrics(bars)
        except Exception as exc:  # noqa: BLE001 — one bad symbol can't kill a chunk
            errors.append((symbol, f"{type(exc).__name__}: {exc}"))
    return rows, errors


@register_engine
class VolumeEngine(PerSymbolBarEngine):
    key = "volume_flow"          # "volume" the column belongs to technical
    pillar = Pillar.VOLUME

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.DAILY_BARS

    def chunk_fn(self):
        return _compute_chunk
