"""Options pillar engine (Milestone 11): positioning read from a single
near-expiry chain SNAPSHOT — explicitly chains, never order flow (free data
has no flow; pretending otherwise would fabricate).

Pure over `ctx.options` — {symbol: {"expiry", "days_to_expiry",
"calls": [rows], "puts": [rows]}} with rows {strike, iv, oi, bid, ask,
volume} — fetched orchestration-side behind a 12-hour TTL cache.

Every feature here is CONTEXTUAL (higher_is_better=None): put/call balance
and skew are hedging-vs-speculation reads, not monotonic quality signals.
iv_rank (today's IV vs its own history) is deliberately DEFERRED until the
point-in-time store accrues enough of our own IV snapshots to rank against —
ranking against a fabricated history would violate the house data contract.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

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

OPTIONS_TTL_SECONDS = 12 * 3600.0
#: A side with fewer valid strikes than this is too illiquid to read — every
#: chain-derived feature goes NaN rather than trusting 2-3 stale quotes.
MIN_VALID_STRIKES = 4
#: IV sanity band: outside (1%, 500%) is a data artifact, not a market.
IV_MIN, IV_MAX = 0.01, 5.0
#: Skew is measured ~5% out-of-the-money on each side — a 25-delta proxy
#: that needs no greeks.
OTM_FRACTION = 0.05


def _valid_rows(rows) -> list[dict]:
    out = []
    for row in rows or []:
        strike = row.get("strike")
        iv = row.get("iv")
        oi = row.get("oi")
        if strike is None or iv is None or oi is None:
            continue
        if oi > 0 and IV_MIN < iv < IV_MAX and strike > 0:
            out.append(row)
    return out


def _iv_nearest(rows: list[dict], target_strike: float) -> float:
    row = min(rows, key=lambda r: abs(r["strike"] - target_strike))
    return float(row["iv"])


def options_features(record: dict, spot: float) -> dict[str, float]:
    nan = math.nan
    out = {"opt_put_oi_share": nan, "opt_atm_iv": nan,
           "opt_iv_skew": nan, "opt_total_oi": nan}

    calls = _valid_rows(record.get("calls"))
    puts = _valid_rows(record.get("puts"))
    if len(calls) < MIN_VALID_STRIKES or len(puts) < MIN_VALID_STRIKES:
        return out

    call_oi = sum(r["oi"] for r in calls)
    put_oi = sum(r["oi"] for r in puts)
    total = call_oi + put_oi
    out["opt_total_oi"] = float(total)
    out["opt_put_oi_share"] = put_oi / total if total > 0 else nan

    if not (math.isfinite(spot) and spot > 0):
        return out

    atm_call = _iv_nearest(calls, spot)
    atm_put = _iv_nearest(puts, spot)
    out["opt_atm_iv"] = (atm_call + atm_put) / 2.0

    otm_put_iv = _iv_nearest(puts, spot * (1.0 - OTM_FRACTION))
    otm_call_iv = _iv_nearest(calls, spot * (1.0 + OTM_FRACTION))
    out["opt_iv_skew"] = otm_put_iv - otm_call_iv
    return out


def _S(key: str, description: str) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.OPTIONS, description=description,
                       lookback_bars=1, requires=Capability.OPTIONS_CHAIN,
                       higher_is_better=None)


SPECS: tuple[FeatureSpec, ...] = (
    _S("opt_put_oi_share",
       "Put open interest / total open interest at the near expiry, 0..1 "
       "(contextual: hedging demand vs call speculation)"),
    _S("opt_atm_iv",
       "At-the-money implied volatility (call/put average at the strike "
       "nearest spot) — the market's priced move"),
    _S("opt_iv_skew",
       f"~{OTM_FRACTION:.0%} OTM put IV minus OTM call IV — positive = "
       "downside protection bid up"),
    _S("opt_total_oi",
       "Total open interest across the near-expiry chain — options-market "
       "attention/liquidity"),
)

_SPEC_KEYS = [spec.key for spec in SPECS]


@register_engine
class OptionsEngine(FeatureEngine):
    key = "options"
    pillar = Pillar.OPTIONS
    cpu_bound = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.OPTIONS_CHAIN

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        payload = ctx.options
        if not payload:
            return self.empty_frame(ctx)
        rows = {}
        for symbol, record in payload.items():
            if symbol not in bars or record is None:
                continue
            frame = bars[symbol]
            try:
                spot = float(frame["Close"].iloc[-1])
            except (KeyError, IndexError, TypeError, ValueError):
                spot = math.nan
            rows[symbol] = options_features(record, spot)
        if not rows:
            return self.empty_frame(ctx)
        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(columns=_SPEC_KEYS).astype("float32")
        df.index.name = "symbol"
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key)


# --------------------------------------------------------------------------
# Payload builder (orchestration side, 12h TTL + budget)
# --------------------------------------------------------------------------

def fetch_options_payload(plan: list[str], provider,
                          cache: TTLCache | None = None,
                          budget: RateBudget | None = None,
                          cancel=None) -> tuple[dict[str, dict], list[str]]:
    """Read-through fetch (see intel.data.fetch): cache hits free, budget
    exhaustion returns the unfetched tail. -> (payload, unfetched)."""
    from app.intel.data.fetch import fetch_payload
    return fetch_payload(plan, provider.fetch_options_chain, cache=cache,
                         namespace="options", ttl_seconds=OPTIONS_TTL_SECONDS,
                         budget=budget, cancel=cancel)
