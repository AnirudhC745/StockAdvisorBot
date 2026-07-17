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
        return Capability.NEWS | Capability.INSIDER

    def fetch_news(self, symbol: str, lookback_days: int = 7) -> list:
        from app.news_data import fetch_company_news  # lazy legacy wrap

        return fetch_company_news(symbol, self._api_key, lookback_days=lookback_days)

    def fetch_insider(self, symbol: str, lookback_days: int = 90) -> dict | None:
        """Finnhub insider-transactions (Form 3/4/5 FILINGS — days delayed,
        never real-time flow), normalized and lookback-filtered. None on
        request failure so callers can retry; a quiet symbol yields
        {"transactions": []} — that is data."""
        import datetime

        from app.news_data import _get  # lazy legacy wrap (shared HTTP path)

        frm = (datetime.date.today()
               - datetime.timedelta(days=max(1, lookback_days)))
        raw = _get("stock/insider-transactions",
                   {"symbol": symbol.upper(), "from": frm.isoformat(),
                    "token": self._api_key})
        if not isinstance(raw, dict) or not isinstance(raw.get("data"), list):
            return None
        transactions = []
        for row in raw["data"]:
            if not isinstance(row, dict):
                continue
            date = row.get("transactionDate") or row.get("filingDate")
            change = row.get("change")
            if not date or change is None:
                continue
            try:
                change = float(change)
            except (TypeError, ValueError):
                continue
            price = row.get("transactionPrice")
            try:
                price = float(price) if price is not None else None
            except (TypeError, ValueError):
                price = None
            transactions.append({
                "date": str(date),
                "change": change,
                "price": price,
                "code": str(row.get("transactionCode") or ""),
                "name": str(row.get("name") or ""),
            })
        transactions.sort(key=lambda t: t["date"], reverse=True)
        return {"transactions": transactions}
