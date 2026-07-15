"""Data-provider abstraction for the screener — now a strangler shim.

The implementation moved to app/intel/data/providers/ (Milestone 2 of the
intelligence platform). This module keeps the screener's original import
surface working unchanged:

    DataProvider          -> intel MarketDataProvider (fetch_history preserved)
    YFinanceProvider      -> intel YFinanceProvider (identical logic, moved)
    PROFILE_FIELDS        -> re-export
    get_provider/register_provider -> intel provider-class registry

New code should import from app.intel.data.providers directly.
"""

from app.intel.data.providers.base import (  # noqa: F401  (re-exports)
    HISTORY_PERIOD,
    PROFILE_FIELDS,
    MarketDataProvider as DataProvider,
    create_provider,
    provider_classes,
)
from app.intel.data.providers.yfinance_provider import YFinanceProvider  # noqa: F401

_default_instance: DataProvider | None = None


def get_provider(name: str = "yfinance") -> DataProvider:
    global _default_instance
    if name == "yfinance":
        if _default_instance is None:
            _default_instance = YFinanceProvider()
        return _default_instance
    try:
        return create_provider(name)
    except Exception as exc:
        raise ValueError(f"Unknown data provider: {name}") from exc


def register_provider(name: str, cls: type[DataProvider]) -> None:
    """Hook for future backends (kept for backward compatibility)."""
    provider_classes.register(name, cls, replace=True)
