"""Generic budgeted, TTL-cached payload fetching (the M10 earnings-fetcher
shape, generalized once three pillars needed it).

Contract: cache hits are free; misses spend budget tokens; when the budget
dies or the caller cancels, the unfetched tail is RETURNED, never guessed —
partial coverage is honest coverage.
"""

from __future__ import annotations

from typing import Callable

from app.intel.data.cache import TTLCache
from app.intel.data.providers.budget import RateBudget


def fetch_payload(plan: list[str], fetch_fn: Callable[[str], dict | None], *,
                  cache: TTLCache | None = None,
                  namespace: str = "payload",
                  ttl_seconds: float = 24 * 3600.0,
                  budget: RateBudget | None = None,
                  cancel=None) -> tuple[dict[str, dict], list[str]]:
    """-> (payload, unfetched). fetch_fn returning None = failed/no data for
    that symbol (attempted, not fabricated, not cached)."""
    payload: dict[str, dict] = {}
    remaining = list(plan)
    for symbol in plan:
        if cancel is not None and cancel():
            break
        if cache is not None:
            hit = cache.get(namespace, symbol, ttl_seconds=ttl_seconds)
            if hit is not None:
                payload[symbol] = hit
                remaining.remove(symbol)
                continue
        if budget is not None and not budget.try_acquire():
            break
        try:
            record = fetch_fn(symbol)
        except Exception:  # noqa: BLE001 — one symbol can't kill the plan
            record = None
        if record is not None:
            payload[symbol] = record
            if cache is not None:
                cache.put(namespace, symbol, record)
        remaining.remove(symbol)
    return payload, remaining
