"""MarketDataProvider — the single upstream chokepoint (ARCHITECTURE.md D3).

A provider advertises Capability flags and implements only the methods it
advertises; every unadvertised method raises DataUnavailable by default, so
"we don't have that data" is a typed, catchable condition — never a silent
fabrication. ProviderSet composes several providers and routes each request
to the first one advertising the needed capability.

House data contract, inherited from the screener and now platform law:
missing data is absent/NaN with provenance — NEVER invented.
"""

from __future__ import annotations

import math

import pandas as pd

from app.intel.core.errors import DataUnavailable
from app.intel.core.registry import Registry
from app.intel.core.types import Capability, Timeframe

#: Enough daily history for SMA200 + 52-week stats + 1-year returns with slack.
HISTORY_PERIOD = "2y"

#: All profile fields a provider MAY supply (the snapshot column each maps to).
#: Fields a provider can't source stay NaN and the UI shows N/A.
PROFILE_FIELDS = [
    "sector", "industry", "country", "market_cap", "employees",
    "dividend_yield_pct", "pe", "forward_pe", "peg", "eps", "revenue",
    "gross_margin_pct", "operating_margin_pct", "profit_margin_pct",
    "debt_to_equity", "current_ratio", "quick_ratio", "book_value",
    "price_to_book", "price_to_sales", "cash", "free_cash_flow",
    "roe_pct", "roa_pct", "inst_own_pct", "insider_own_pct",
    "short_float_pct", "float_shares", "shares_outstanding",
    "beta_reported", "recommendation",
    # Growth rates (added M10 for the fundamentals pillar; cached profiles
    # fetched before this simply lack them -> NaN until re-enriched).
    "revenue_growth_pct", "earnings_growth_pct",
]


def num(value) -> float | None:
    """Coerce a provider value to float, mapping junk to None (never invent)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def pct(value) -> float | None:
    out = num(value)
    return out * 100.0 if out is not None else None


class MarketDataProvider:
    """Base adapter. Subclasses override `capabilities()` and exactly the
    fetch methods those capabilities promise. Duck-typing suffices for
    callers; subclassing buys the raising defaults."""

    name: str = "base"

    def capabilities(self) -> Capability:
        return Capability.NONE

    def _unsupported(self, capability: Capability, what: str) -> DataUnavailable:
        return DataUnavailable(
            f"provider {self.name!r} does not supply {what} "
            f"(missing capability {capability.name})")

    # ---- bars ------------------------------------------------------------------

    def fetch_bars(self, symbols: list[str], timeframe: Timeframe = Timeframe.DAILY,
                   period: str = HISTORY_PERIOD) -> dict[str, pd.DataFrame]:
        """OHLCV per symbol (columns incl. Open/High/Low/Close/Volume,
        DatetimeIndex). Symbols that fail are simply ABSENT from the result."""
        raise self._unsupported(Capability.DAILY_BARS, "price bars")

    def fetch_history(self, symbols: list[str],
                      period: str = HISTORY_PERIOD) -> dict[str, pd.DataFrame]:
        """Legacy-compatible alias for daily bars (the screener's calling
        convention). Kept so the strangler shim is a pure re-export."""
        return self.fetch_bars(symbols, Timeframe.DAILY, period)

    # ---- profiles --------------------------------------------------------------

    def fetch_profile(self, symbol: str) -> dict | None:
        """One company's profile, keys from PROFILE_FIELDS. None = fetch
        failed (retryable); a sparse dict = worked but source is thin."""
        raise self._unsupported(Capability.PROFILES, "company profiles")

    # ---- news ------------------------------------------------------------------

    def fetch_news(self, symbol: str, lookback_days: int = 7) -> list:
        """Recent Article objects for one symbol, newest first; [] on error."""
        raise self._unsupported(Capability.NEWS, "company news")

    # ---- earnings ----------------------------------------------------------------

    def fetch_earnings(self, symbol: str) -> dict | None:
        """{"next_report": iso|None, "surprises": [{"date", "surprise_pct"},
        newest first]} — None on failure (retryable), never fabricated."""
        raise self._unsupported(Capability.EARNINGS, "earnings calendar/surprises")

    # ---- insider -----------------------------------------------------------------

    def fetch_insider(self, symbol: str, lookback_days: int = 90) -> dict | None:
        """{"transactions": [{"date", "change", "price", "code", "name"},
        newest first]} from insider FILINGS (not real-time flow)."""
        raise self._unsupported(Capability.INSIDER, "insider transactions")

    # ---- options -----------------------------------------------------------------

    def fetch_options_chain(self, symbol: str) -> dict | None:
        """{"expiry": iso, "days_to_expiry": float, "calls": [...], "puts":
        [...]} for ONE near expiry — a chain SNAPSHOT, never order flow."""
        raise self._unsupported(Capability.OPTIONS_CHAIN, "an options chain")


class ProviderSet:
    """An ordered collection of providers, routed by capability. The union of
    capabilities is what engines gate against; per-request routing picks the
    FIRST provider advertising the capability (order = config order)."""

    def __init__(self, providers: list[MarketDataProvider]):
        self._providers = list(providers)

    def capabilities(self) -> Capability:
        combined = Capability.NONE
        for provider in self._providers:
            combined |= provider.capabilities()
        return combined

    def for_capability(self, capability: Capability) -> MarketDataProvider:
        for provider in self._providers:
            if capability in provider.capabilities():
                return provider
        names = [p.name for p in self._providers] or ["<empty set>"]
        raise DataUnavailable(
            f"no configured provider supplies {capability.name} (have: {names})")

    def __iter__(self):
        return iter(self._providers)

    def __len__(self) -> int:
        return len(self._providers)


#: Provider classes register here by name; config's data.providers list
#: resolves through this registry at the composition root.
provider_classes: Registry[type] = Registry("data provider")


def create_provider(name: str, **kwargs) -> MarketDataProvider:
    """Instantiate a registered provider class by name."""
    return provider_classes.get(name)(**kwargs)
