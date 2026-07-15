"""Finnhub adapter — news today, insider transactions in Milestone 11.

Thin capability-gated wrapper over the existing vetted fetch code in
app/news_data.py (lazy-imported so it stays out of intel's static import
graph). The news engine's internals stay where they are until Milestone 9;
this adapter just makes Finnhub visible to the platform's capability routing.

The API key is injected by the composition root (it lives in state.json) —
this module never reads app state itself.
"""

from __future__ import annotations

import logging

from app.intel.core.types import Capability
from app.intel.data.providers.base import MarketDataProvider, provider_classes

log = logging.getLogger(__name__)


@provider_classes.add(key="finnhub")
class FinnhubProvider(MarketDataProvider):
    name = "finnhub"

    def __init__(self, api_key: str = ""):
        self._api_key = api_key or ""

    def capabilities(self) -> Capability:
        # No key -> no capabilities: engines gate out instead of erroring.
        if not self._api_key:
            return Capability.NONE
        return Capability.NEWS

    def fetch_news(self, symbol: str, lookback_days: int = 7) -> list:
        from app.news_data import fetch_company_news  # lazy legacy wrap

        return fetch_company_news(symbol, self._api_key, lookback_days=lookback_days)
