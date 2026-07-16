"""Earnings pillar engine (Milestone 10): calendar proximity, surprise
history, and the post-earnings-announcement-drift window.

Pure over `ctx.earnings` — {symbol: {"next_report": iso|None,
"surprises": [{"date", "surprise_pct"}, newest first]}} — with the
payload fetched orchestration-side through the provider's EARNINGS
capability behind a 24-hour TTL cache (earnings dates move slowly; the
free tier's per-symbol calls must not be re-paid within a day).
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

PEAD_WINDOW_DAYS = 14.0        # ~10 trading days: the drift's classic span
PEAD_MIN_SURPRISE_PCT = 2.0    # inside ±2% is noise, not a surprise
EARNINGS_TTL_SECONDS = 24 * 3600.0


def _days_between(later_iso, as_of: pd.Timestamp) -> float | None:
    try:
        stamp = pd.Timestamp(later_iso)
    except (TypeError, ValueError):
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_localize(None)
    return (stamp - as_of).total_seconds() / 86400.0


def earnings_features(record: dict, as_of: pd.Timestamp) -> dict[str, float]:
    surprises = record.get("surprises") or []

    days_to = _days_between(record.get("next_report"), as_of)
    days_to_report = days_to if days_to is not None and days_to >= 0 else math.nan

    if surprises:
        last = float(surprises[0].get("surprise_pct", math.nan))
        streak = 0.0
        for row in surprises:
            value = float(row.get("surprise_pct", math.nan))
            if math.isfinite(value) and value > 0:
                streak += 1
            else:
                break
        age = _days_between(surprises[0].get("date"), as_of)
        in_window = (age is not None and -PEAD_WINDOW_DAYS <= age <= 0)
        if in_window and math.isfinite(last) and abs(last) >= PEAD_MIN_SURPRISE_PCT:
            pead = 1.0 if last > 0 else -1.0
        else:
            pead = 0.0
    else:
        last, streak, pead = math.nan, math.nan, 0.0

    return {
        "earn_days_to_report": days_to_report,
        "earn_last_surprise_pct": last,
        "earn_surprise_streak": streak,
        "earn_pead_window": pead,
    }


def _S(key: str, description: str, hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.EARNINGS, description=description,
                       lookback_bars=1, requires=Capability.EARNINGS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("earn_days_to_report",
       "Calendar days to the next scheduled report (contextual: proximity "
       "is catalyst AND risk)"),
    _S("earn_last_surprise_pct",
       "Most recent EPS surprise % — beats echo", True),
    _S("earn_surprise_streak",
       "Consecutive positive surprises — chronic sandbaggers keep beating", True),
    _S("earn_pead_window",
       f"Post-earnings drift window: +1/-1 inside {PEAD_WINDOW_DAYS:.0f} days "
       f"of a >=±{PEAD_MIN_SURPRISE_PCT:.0f}% surprise (signed), else 0 — "
       "the most replicated anomaly in the literature", True),
)

_SPEC_KEYS = [spec.key for spec in SPECS]


@register_engine
class EarningsEngine(FeatureEngine):
    key = "earnings"
    pillar = Pillar.EARNINGS
    cpu_bound = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.EARNINGS

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        payload = ctx.earnings
        if not payload:
            return self.empty_frame(ctx)
        rows = {symbol: earnings_features(record, ctx.as_of)
                for symbol, record in payload.items()
                if symbol in bars and record is not None}
        if not rows:
            return self.empty_frame(ctx)
        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(columns=_SPEC_KEYS).astype("float32")
        df.index.name = "symbol"
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key)


# --------------------------------------------------------------------------
# Payload builder (orchestration side, 24h TTL + budget)
# --------------------------------------------------------------------------

def fetch_earnings_payload(plan: list[str], provider,
                           cache: TTLCache | None = None,
                           budget: RateBudget | None = None,
                           cancel=None) -> tuple[dict[str, dict], list[str]]:
    """Read-through fetch: cache hits are free; misses spend budget tokens;
    when the budget dies the unfetched tail is RETURNED, not guessed.
    -> (payload, unfetched)."""
    payload: dict[str, dict] = {}
    remaining = list(plan)
    for symbol in plan:
        if cancel is not None and cancel():
            break
        if cache is not None:
            hit = cache.get("earnings", symbol, ttl_seconds=EARNINGS_TTL_SECONDS)
            if hit is not None:
                payload[symbol] = hit
                remaining.remove(symbol)
                continue
        if budget is not None and not budget.try_acquire():
            break
        try:
            record = provider.fetch_earnings(symbol)
        except Exception:  # noqa: BLE001 — one symbol can't kill the plan
            record = None
        if record is not None:
            payload[symbol] = record
            if cache is not None:
                cache.put("earnings", symbol, record)
        remaining.remove(symbol)
    return payload, remaining
