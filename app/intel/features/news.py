"""News-intelligence pillar engine (Milestone 9).

Split of responsibilities (the no-network-in-engines rule, ARCHITECTURE D2):

  * `NewsEngine.compute()` is PURE: it featurizes the `ctx.news_signals`
    payload — analyzed signal dicts per symbol — and never fetches.
  * Payload builders live beside it, called by the orchestration side:
      - `signals_from_history()` — free: reuses the signal records the
        app's News/Discover scans already persist in state.json. Watchlist
        symbols are the covered set (the news tab scans them all, so a
        watchlist symbol with no records is genuinely "scanned and quiet").
      - `plan_news_fetch()` + `fetch_news_signals()` — the rate-budgeted
        live path: watchlist first, then liquidity-ranked, stopping cleanly
        when the budget runs dry (unfetched symbols reported, not guessed).

Coverage semantics (the acceptance rule): a symbol present in the payload
with zero signals is quiet — counts of 0, net flow 0. A symbol ABSENT from
the payload was never scanned — its whole news pillar stays NaN and the
scorer renormalizes with a visible skip stamp.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

import pandas as pd

from app.intel.core.types import Capability, Pillar
from app.intel.data.providers.budget import RateBudget
from app.intel.features.base import (
    FeatureEngine,
    FeatureFrame,
    FeatureSpec,
    SweepContext,
)
from app.intel.features.registry import register_engine

log = logging.getLogger(__name__)

LOOKBACK_DAYS = 7
DECAY_HALF_LIFE_DAYS = 3.0
NOVELTY_WINDOW_DAYS = 2.0


# --------------------------------------------------------------------------
# Feature math (pure, oracle-testable)
# --------------------------------------------------------------------------

def _age_days(record: dict, as_of: pd.Timestamp) -> float | None:
    stamp = record.get("timestamp") or record.get("published")
    try:
        published = pd.Timestamp(stamp)
    except (TypeError, ValueError):
        return None
    if published.tzinfo is not None:
        published = published.tz_localize(None)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_localize(None)
    return max(0.0, (as_of - published).total_seconds() / 86400.0)


def news_features(signals: list[dict], as_of: pd.Timestamp) -> dict[str, float]:
    """Featurize one covered symbol's analyzed signals (7-day window)."""
    aged = []
    for record in signals:
        age = _age_days(record, as_of)
        if age is not None and age <= LOOKBACK_DAYS:
            aged.append((age, record))

    buys = [a for a in aged if a[1].get("signal") == "BUY"]
    sells = [a for a in aged if a[1].get("signal") == "SELL"]

    net = 0.0
    for age, record in aged:
        direction = {"BUY": 1.0, "SELL": -1.0}.get(record.get("signal"), 0.0)
        importance = float(record.get("importance", 0) or 0) / 100.0
        net += direction * importance * 0.5 ** (age / DECAY_HALF_LIFE_DAYS)

    ages = [age for age, _r in aged]
    return {
        "news_count_7d": float(len(aged)),
        "news_buy_count_7d": float(len(buys)),
        "news_sell_count_7d": float(len(sells)),
        "news_net_signal_7d": net,
        "news_max_importance_7d": (max(float(r.get("importance", 0) or 0)
                                       for _a, r in aged) if aged else math.nan),
        # First mention: coverage that BEGAN inside the novelty window —
        # fresh stories on quiet names move harder than the tenth headline.
        "news_novelty": ((1.0 if max(ages) <= NOVELTY_WINDOW_DAYS else 0.0)
                         if aged else math.nan),
        "news_recency_days": (min(ages) if aged else math.nan),
    }


def _S(key: str, description: str, hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.NEWS, description=description,
                       lookback_bars=1, requires=Capability.NEWS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("news_count_7d",
       "Analyzed news signals in 7 days — attention level (contextual: "
       "attention cuts both ways)"),
    _S("news_buy_count_7d",
       "Strong BUY-graded stories in 7 days (importance/confidence gated "
       "upstream by the news engine)", True),
    _S("news_sell_count_7d",
       "Strong SELL-graded stories in 7 days", False),
    _S("news_net_signal_7d",
       "Importance-weighted net news flow with a 3-day half-life — the "
       "pillar's flagship: recent big stories dominate, stale ones fade", True),
    _S("news_max_importance_7d",
       "Strongest single story's importance 0-100 (direction-neutral)"),
    _S("news_novelty",
       "1 when coverage BEGAN within 2 days — first mentions move quiet "
       "names hardest (direction-neutral amplifier)"),
    _S("news_recency_days",
       "Days since the latest signal (contextual)"),
)

_SPEC_KEYS = [spec.key for spec in SPECS]


# --------------------------------------------------------------------------
# Engine (pure over the payload)
# --------------------------------------------------------------------------

@register_engine
class NewsEngine(FeatureEngine):
    key = "news"
    pillar = Pillar.NEWS
    cpu_bound = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.NEWS

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        payload = ctx.news_signals
        if not payload:
            return self.empty_frame(ctx)          # sweep records the skip
        rows = {symbol: news_features(signals, ctx.as_of)
                for symbol, signals in payload.items()
                if symbol in bars}                # stay inside the universe
        if not rows:
            return self.empty_frame(ctx)
        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(columns=_SPEC_KEYS).astype("float32")
        df.index.name = "symbol"
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key)


# --------------------------------------------------------------------------
# Payload builders (orchestration side)
# --------------------------------------------------------------------------

def signals_from_history(state: dict, as_of: pd.Timestamp,
                         lookback_days: int = LOOKBACK_DAYS) -> dict[str, list]:
    """Free payload from the records the app's News/Discover scans already
    persist. Watchlist symbols form the covered set (empty list = scanned
    and quiet); non-watchlist symbols appear only when Discover found them."""
    from app.storage import watchlist_symbols

    payload: dict[str, list] = {s: [] for s in watchlist_symbols(state)}
    for record in (state.get("news_history", [])
                   + state.get("discovery_history", [])):
        symbol = record.get("symbol")
        if not symbol:
            continue
        age = _age_days(record, as_of)
        if age is None or age > lookback_days:
            continue
        payload.setdefault(symbol, []).append(record)
    return payload


def plan_news_fetch(universe: list[str], watchlist: list[str],
                    dollar_volume: Mapping[str, float],
                    max_symbols: int) -> list[str]:
    """Watchlist first (in order), then the rest of the universe by dollar
    volume descending, deduped, capped at max_symbols."""
    plan: list[str] = []
    seen: set[str] = set()
    for symbol in watchlist:
        if symbol in seen or symbol not in set(universe) | set(watchlist):
            continue
        plan.append(symbol)
        seen.add(symbol)
    ranked = sorted((s for s in universe if s not in seen),
                    key=lambda s: -(dollar_volume.get(s) or 0.0))
    plan.extend(ranked)
    return plan[:max_symbols]


def fetch_news_signals(plan: list[str], provider, settings: dict,
                       budget: RateBudget | None = None,
                       progress=None, cancel=None) -> tuple[dict[str, list], list[str]]:
    """Execute a fetch plan through the (Finnhub) provider + the existing
    news analyzer. STOPS when the rate budget is exhausted — unfetched
    symbols are RETURNED, never silently guessed at. -> (payload, unfetched)."""
    from app.news_analyzer import analyze

    payload: dict[str, list] = {}
    remaining = list(plan)
    for i, symbol in enumerate(plan):
        if cancel is not None and cancel():
            break
        if budget is not None and not budget.try_acquire():
            log.info("news fetch budget exhausted after %d symbols", i)
            break
        try:
            articles = provider.fetch_news(
                symbol, lookback_days=int(settings.get("news_lookback_days", 7)))
            signals, _backend = analyze(articles, settings)
            payload[symbol] = [s.to_record() for s in signals]
        except Exception:  # noqa: BLE001 — one symbol can't kill the plan
            log.exception("news fetch failed for %s", symbol)
            payload[symbol] = []
        remaining.remove(symbol)
        if progress is not None:
            progress(i + 1, len(plan), f"News {i + 1}/{len(plan)}")
    return payload, remaining
