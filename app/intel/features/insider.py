"""Insider pillar engine (Milestone 11): open-market buying pressure from
insider FILINGS (Form 3/4/5 — days delayed, never real-time flow).

Pure over `ctx.insider` — {symbol: {"transactions": [{"date", "change",
"price", "code", "name"}, newest first]}} — fetched orchestration-side
through the provider's INSIDER capability behind a 24-hour TTL cache.

Signal design: the literature's edge is in open-market PURCHASES (code P) —
insiders buy for one reason. Sales (code S) are noisy (diversification, tax,
10b5-1 plans), so selling features are contextual, never scored. Award
grants/exercises (A/M/G/F codes) are compensation, not conviction — excluded
from every dollar figure.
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

INSIDER_LOOKBACK_DAYS = 90.0
CLUSTER_WINDOW_DAYS = 30.0
CLUSTER_MIN_BUYERS = 3
INSIDER_TTL_SECONDS = 24 * 3600.0

#: Open-market transaction codes (SEC Form 4 table 1). Everything else —
#: awards (A), option exercises (M), gifts (G), tax withholding (F) — is
#: compensation mechanics, not a conviction trade.
BUY_CODE = "P"
SELL_CODE = "S"


def _parse_date(value) -> pd.Timestamp | None:
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if stamp is pd.NaT:
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    return stamp


def insider_features(record: dict, as_of: pd.Timestamp) -> dict[str, float]:
    """One symbol's features from its filings record. A record with zero
    transactions was CHECKED and is quiet — zeros are honest there (unlike an
    absent symbol, which stays NaN via payload absence)."""
    if as_of.tzinfo is not None:
        as_of = as_of.tz_localize(None)
    window_start = as_of - pd.Timedelta(days=INSIDER_LOOKBACK_DAYS)

    buy_usd = 0.0
    sell_usd = 0.0
    buyers: set[str] = set()
    sellers: set[str] = set()
    buy_events: list[tuple[pd.Timestamp, str]] = []

    for row in record.get("transactions") or []:
        stamp = _parse_date(row.get("date"))
        # PIT guard: the payload may span other windows; measure strictly
        # inside (as_of - 90d, as_of].
        if stamp is None or stamp > as_of or stamp < window_start:
            continue
        code = str(row.get("code") or "").upper()
        if code not in (BUY_CODE, SELL_CODE):
            continue
        try:
            change = float(row.get("change"))
        except (TypeError, ValueError):
            continue
        name = str(row.get("name") or "").strip().upper()
        price = row.get("price")
        try:
            dollars = abs(change) * float(price) if price is not None else None
        except (TypeError, ValueError):
            dollars = None
        if code == BUY_CODE:
            if name:
                buyers.add(name)
                buy_events.append((stamp, name))
            if dollars is not None:
                buy_usd += dollars
        else:
            if name:
                sellers.add(name)
            if dollars is not None:
                sell_usd += dollars

    total = buy_usd + sell_usd
    ratio = buy_usd / total if total > 0 else math.nan

    cluster = 0.0
    if len(buyers) >= CLUSTER_MIN_BUYERS:
        events = sorted(buy_events)
        span = pd.Timedelta(days=CLUSTER_WINDOW_DAYS)
        for i, (start, _n) in enumerate(events):
            names = {name for stamp, name in events[i:] if stamp - start <= span}
            if len(names) >= CLUSTER_MIN_BUYERS:
                cluster = 1.0
                break

    return {
        "insider_net_buy_usd_90d": buy_usd - sell_usd,
        "insider_buy_ratio_90d": ratio,
        "insider_buyers_90d": float(len(buyers)),
        "insider_cluster_buy": cluster,
        "insider_sellers_90d": float(len(sellers)),
    }


def _S(key: str, description: str, hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.INSIDER, description=description,
                       lookback_bars=1, requires=Capability.INSIDER,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("insider_net_buy_usd_90d",
       "Open-market insider buys minus sells over 90 days, in dollars "
       "(P/S codes only — grants/exercises excluded)", True),
    _S("insider_buy_ratio_90d",
       "Buy dollars / (buy + sell dollars), 0..1; NaN when no open-market "
       "activity (0/0 is not a ratio)", True),
    _S("insider_buyers_90d",
       "Distinct open-market buyers in 90 days — breadth beats size", True),
    _S("insider_cluster_buy",
       f"1 when >= {CLUSTER_MIN_BUYERS} distinct insiders bought within any "
       f"{CLUSTER_WINDOW_DAYS:.0f}-day span — the classic cluster-buy signal",
       True),
    _S("insider_sellers_90d",
       "Distinct open-market sellers in 90 days (contextual: selling is "
       "noisy — plans, taxes, diversification — so it is never scored)"),
)

_SPEC_KEYS = [spec.key for spec in SPECS]


@register_engine
class InsiderEngine(FeatureEngine):
    key = "insider"
    pillar = Pillar.INSIDER
    cpu_bound = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.INSIDER

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        payload = ctx.insider
        if not payload:
            return self.empty_frame(ctx)
        rows = {symbol: insider_features(record, ctx.as_of)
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

def fetch_insider_payload(plan: list[str], provider,
                          cache: TTLCache | None = None,
                          budget: RateBudget | None = None,
                          cancel=None) -> tuple[dict[str, dict], list[str]]:
    """Read-through fetch (see intel.data.fetch): cache hits free, budget
    exhaustion returns the unfetched tail. -> (payload, unfetched)."""
    from app.intel.data.fetch import fetch_payload
    return fetch_payload(plan, provider.fetch_insider, cache=cache,
                         namespace="insider", ttl_seconds=INSIDER_TTL_SECONDS,
                         budget=budget, cancel=cancel)
