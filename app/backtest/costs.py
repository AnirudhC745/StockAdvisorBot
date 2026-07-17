"""Liquidity-bucketed transaction costs (Milestone 15).

The legacy model charges one flat `slippage_pct` on every fill — fine for
mega-caps, delusional for a $2M/day small-cap. The liquidity model prices
each fill from the symbol's TRAILING 20-day average dollar volume as of
the PREVIOUS session (strictly causal — today's volume isn't known at
today's open), mapped to a per-side cost in basis points that bundles
half-spread + market impact:

    large  >= $50M/day   ->   5 bps
    mid    >= $5M/day    ->  15 bps
    small  >= $0.5M/day  ->  40 bps
    micro  below / unknown -> 80 bps

Unknown (warm-up) liquidity gets the MOST conservative bucket — pretending
a symbol is cheap to trade before we can measure it would flatter every
early trade.
"""

from __future__ import annotations

import pandas as pd

from app.backtest.config import COST_LIQUIDITY, BacktestConfig

ADV_WINDOW = 20

#: (threshold in $/day, bucket name, per-side cost in bps)
BUCKETS: tuple[tuple[float, str, float], ...] = (
    (50e6, "large", 5.0),
    (5e6, "mid", 15.0),
    (0.5e6, "small", 40.0),
)
MICRO_BUCKET = ("micro", 80.0)


def liquidity_bucket(avg_dollar_volume: float) -> tuple[str, float]:
    """(bucket name, per-side bps) for a trailing average dollar volume.
    NaN / non-positive = unknown = micro."""
    if avg_dollar_volume is None or not (avg_dollar_volume > 0):
        return MICRO_BUCKET
    for threshold, name, bps in BUCKETS:
        if avg_dollar_volume >= threshold:
            return (name, bps)
    return MICRO_BUCKET


def trailing_adv(bars: pd.DataFrame) -> pd.Series:
    """Trailing 20-day average dollar volume, shifted one session so the
    value AT day T is known BEFORE T's open (causal by construction)."""
    dollar = bars["Close"] * bars["Volume"]
    return dollar.rolling(ADV_WINDOW).mean().shift(1)


def make_slippage_fn(cfg: BacktestConfig, signals: dict):
    """-> slip(symbol, ts) giving the per-side cost FRACTION for a fill.

    cost_model == "fixed" returns the legacy constant — every pre-M15
    backtest reproduces exactly. "liquidity" looks up the symbol's causal
    ADV at the fill date and prices the bucket."""
    if cfg.cost_model != COST_LIQUIDITY:
        flat = cfg.slippage_pct / 100.0
        return lambda symbol, ts: flat

    adv_by_symbol = {symbol: trailing_adv(sig.bars)
                     for symbol, sig in signals.items()}

    def slip(symbol: str, ts) -> float:
        series = adv_by_symbol.get(symbol)
        value = None
        if series is not None and ts in series.index:
            value = series.loc[ts]
            value = float(value) if pd.notna(value) else None
        _name, bps = liquidity_bucket(value)
        return bps / 10_000.0

    return slip
