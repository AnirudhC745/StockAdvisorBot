"""Fundamentals pillar engine (Milestone 10): valuation, quality, and
growth — sector-relative where absolute levels are meaningless.

Data source (v1): the company-profile cache the screener's enrichment
worker already maintains — zero new network. Statement-level time series
(margin *trends*, revenue trajectories) are a later refinement; today's
ratios are what the free tier reliably supplies.

Three honesty rules baked in:
  * Negative P/E is NOT "cheap" — earnings yield is NaN for loss-makers
    rather than a misleadingly extreme value (same for sales yield when
    P/S is non-positive).
  * A profile older than `max_age_days` is stale, not data: the symbol
    drops out of coverage (skip stamp) instead of scoring on fossils.
  * Sector-relative features need a >= 3-peer cohort and a known sector —
    otherwise NaN, exactly like trend_rs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping

import numpy as np
import pandas as pd

from app.intel.core.types import Capability, Pillar
from app.intel.features.base import (
    FeatureEngine,
    FeatureFrame,
    FeatureSpec,
    SweepContext,
)
from app.intel.features.registry import register_engine

MAX_PROFILE_AGE_DAYS = 7
MIN_SECTOR_COHORT = 3


def _num(profile: dict, key: str) -> float:
    value = profile.get(key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def fundamental_features(profile: dict) -> dict[str, float]:
    """Raw per-symbol features from one cached profile dict."""
    pe = _num(profile, "pe")
    ps = _num(profile, "price_to_sales")
    fcf = _num(profile, "free_cash_flow")
    mcap = _num(profile, "market_cap")
    return {
        # Valuation as yields: orientation is uniform (higher = cheaper)
        # and loss-makers are honestly unrankable, not "expensive".
        "fund_earnings_yield": (1.0 / pe if pe > 0 else math.nan),
        "fund_sales_yield": (1.0 / ps if ps > 0 else math.nan),
        "fund_fcf_yield": (fcf / mcap if mcap > 0 and math.isfinite(fcf)
                           else math.nan),
        # Quality.
        "fund_profit_margin_pct": _num(profile, "profit_margin_pct"),
        "fund_roe_pct": _num(profile, "roe_pct"),
        "fund_debt_to_equity": _num(profile, "debt_to_equity"),
        # Growth (fields added to PROFILE_FIELDS in M10; older cached
        # profiles lack them -> NaN until the next enrichment pass).
        "fund_revenue_growth_pct": _num(profile, "revenue_growth_pct"),
        "fund_earnings_growth_pct": _num(profile, "earnings_growth_pct"),
        # Contextual (never scored, inform UI/ML).
        "fund_inst_own_pct": _num(profile, "inst_own_pct"),
        "fund_short_float_pct": _num(profile, "short_float_pct"),
    }


def _S(key: str, description: str, hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.FUNDAMENTALS, description=description,
                       lookback_bars=1, requires=Capability.PROFILES,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("fund_earnings_yield",
       "Trailing earnings yield (1/PE, profitable companies only) — cheap "
       "cash earnings, orientation-safe unlike raw PE", True),
    _S("fund_sales_yield",
       "Sales yield (1/PS) — valuation floor for low-margin or investing "
       "phases", True),
    _S("fund_fcf_yield",
       "Free-cash-flow yield vs market cap — the valuation metric hardest "
       "to window-dress", True),
    _S("fund_profit_margin_pct", "Net profit margin — pricing power", True),
    _S("fund_roe_pct", "Return on equity — capital efficiency", True),
    _S("fund_debt_to_equity",
       "Debt/equity — balance-sheet fragility (lower is better)", False),
    _S("fund_revenue_growth_pct", "Revenue growth YoY %", True),
    _S("fund_earnings_growth_pct", "Earnings growth YoY %", True),
    _S("fund_inst_own_pct", "Institutional ownership % (contextual)"),
    _S("fund_short_float_pct",
       "Short interest as % of float (contextual: squeeze fuel or informed "
       "bears — direction is situational)"),
    # Sector-relative: subtract the sector cohort median so a bank is
    # judged against banks. All inputs pre-oriented, so higher = better.
    _S("fund_ey_vs_sector",
       "Earnings yield minus sector median — cheap FOR ITS SECTOR", True),
    _S("fund_margin_vs_sector",
       "Profit margin minus sector median — best operator in the room", True),
    _S("fund_roe_vs_sector",
       "ROE minus sector median", True),
    _S("fund_growth_vs_sector",
       "Revenue growth minus sector median — growing faster than peers", True),
)

_SECTOR_RELS = (("fund_ey_vs_sector", "fund_earnings_yield"),
                ("fund_margin_vs_sector", "fund_profit_margin_pct"),
                ("fund_roe_vs_sector", "fund_roe_pct"),
                ("fund_growth_vs_sector", "fund_revenue_growth_pct"))

_SPEC_KEYS = [spec.key for spec in SPECS]


@register_engine
class FundamentalsEngine(FeatureEngine):
    key = "fundamentals"
    pillar = Pillar.FUNDAMENTALS
    cpu_bound = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.PROFILES

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        payload = ctx.fundamentals
        if not payload:
            return self.empty_frame(ctx)
        rows = {symbol: fundamental_features(profile)
                for symbol, profile in payload.items() if symbol in bars}
        if not rows:
            return self.empty_frame(ctx)
        df = pd.DataFrame.from_dict(rows, orient="index")

        # Sector-relative pass (whole payload in hand; no memo to bypass).
        sectors = ctx.sector_by_symbol or {}
        sector = pd.Series({s: (sectors.get(s) or np.nan) for s in df.index},
                           dtype=object)
        for out_key, raw_key in _SECTOR_RELS:
            values = df[raw_key]
            grouped = values.groupby(sector)
            medians = grouped.transform("median")
            cohort = grouped.transform("count")
            df[out_key] = (values - medians).where(cohort >= MIN_SECTOR_COHORT)

        df = df.reindex(columns=_SPEC_KEYS).astype("float32")
        df.index.name = "symbol"
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key)


# --------------------------------------------------------------------------
# Payload builder (orchestration side)
# --------------------------------------------------------------------------

def profiles_payload(profiles_cache: dict, symbols: list[str],
                     max_age_days: float = MAX_PROFILE_AGE_DAYS,
                     now: float | None = None) -> dict[str, dict]:
    """Covered = has a successful profile fetched within `max_age_days`.
    Stale or failed entries drop out of coverage entirely — a fossil ratio
    scoring against today's prices is fabrication by another name."""
    now = time.time() if now is None else now
    cutoff = now - max_age_days * 86400.0
    payload: dict[str, dict] = {}
    for symbol in symbols:
        entry = profiles_cache.get(symbol)
        if not entry or entry.get("data") is None:
            continue
        if float(entry.get("fetched_at", 0.0)) < cutoff:
            continue
        payload[symbol] = entry["data"]
    return payload
