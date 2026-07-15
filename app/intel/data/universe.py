"""UniverseService — the platform's view of "which symbols exist".

Wraps the screener's proven universe loader (TTL-cached NYSE/NASDAQ/AMEX
list with stale-cache and built-in fallbacks) behind an injectable seam. The
legacy loader is lazy-imported so app.screener stays out of intel's static
import graph; the loader moves here wholesale in a later milestone.

Known, documented limitation (ARCHITECTURE.md §3): the CURRENT universe list
is survivorship-biased — it contains today's listings only. The PIT store
compensates going forward by freezing each day's universe into that day's
partitions.
"""

from __future__ import annotations

from typing import Callable


class UniverseService:
    def __init__(self, loader: Callable[..., list[dict]] | None = None):
        self._loader = loader

    def _load(self, force_refresh: bool = False) -> list[dict]:
        if self._loader is not None:
            return self._loader(force_refresh=force_refresh)
        from app.screener.universe import load_universe  # lazy legacy wrap
        return load_universe(force_refresh=force_refresh)

    def symbols(self, force_refresh: bool = False) -> list[dict]:
        """[{symbol, name, exchange}, ...] for the whole tradable universe."""
        return self._load(force_refresh=force_refresh)

    def identity(self, force_refresh: bool = False) -> dict[str, dict]:
        """{symbol: {symbol, name, exchange}} for O(1) identity lookups."""
        return {row["symbol"]: row for row in self._load(force_refresh=force_refresh)}
