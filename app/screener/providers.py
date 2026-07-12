"""Data-provider abstraction for the screener.

The scanner and UI only ever talk to a DataProvider, so richer sources
(Polygon, Finnhub, Alpaca, TwelveData, ...) can be plugged in later by adding a
subclass and registering it -- no UI rewrite. yfinance is the default and only
built-in backend today.

Two responsibilities:
  fetch_history(symbols)  -- batch daily OHLCV, {symbol: DataFrame}
  fetch_profile(symbol)   -- one company's fundamentals/profile as a flat dict
                             (missing fields simply absent; never fabricated)
"""

import logging
import math

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

# Enough daily history for SMA200 + 52-week stats + 1-year returns with slack.
HISTORY_PERIOD = "2y"

# All profile fields a provider MAY supply, and the snapshot column each maps
# to. Fields a provider can't source stay NaN and the UI shows N/A.
PROFILE_FIELDS = [
    "sector", "industry", "country", "market_cap", "employees",
    "dividend_yield_pct", "pe", "forward_pe", "peg", "eps", "revenue",
    "gross_margin_pct", "operating_margin_pct", "profit_margin_pct",
    "debt_to_equity", "current_ratio", "quick_ratio", "book_value",
    "price_to_book", "price_to_sales", "cash", "free_cash_flow",
    "roe_pct", "roa_pct", "inst_own_pct", "insider_own_pct",
    "short_float_pct", "float_shares", "shares_outstanding",
    "beta_reported", "recommendation",
]


class DataProvider:
    """Interface. Subclass per data source."""

    name = "base"

    def fetch_history(self, symbols: list[str],
                      period: str = HISTORY_PERIOD) -> dict[str, pd.DataFrame]:
        """Daily OHLCV per symbol (columns Open/High/Low/Close/Volume,
        DatetimeIndex). `period` is a yfinance-style span ("2y", "1mo", ...)
        so incremental refreshes can fetch just the gap. Symbols that fail
        are simply absent from the result."""
        raise NotImplementedError

    def fetch_profile(self, symbol: str) -> dict | None:
        """Company profile/fundamentals for one symbol, keys from
        PROFILE_FIELDS. None means the fetch failed (retryable); an empty-ish
        dict means it worked but the source has little data."""
        raise NotImplementedError


def _num(value):
    """Coerce a provider value to float, mapping junk to None (never invent)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _pct(value):
    out = _num(value)
    return out * 100.0 if out is not None else None


class YFinanceProvider(DataProvider):
    name = "yfinance"

    #: yf.download handles its own thread pool per call; chunking bounds
    #: memory and gives the scanner natural progress/cancel points.
    chunk_size = 200

    def fetch_history(self, symbols: list[str],
                      period: str = HISTORY_PERIOD) -> dict[str, pd.DataFrame]:
        if not symbols:
            return {}
        try:
            data = yf.download(
                tickers=list(symbols),
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception:
            log.exception("Batch history download failed (%d symbols)", len(symbols))
            return {}
        if data is None or data.empty:
            return {}

        out = {}
        if not isinstance(data.columns, pd.MultiIndex):
            # Some yfinance versions return single-ticker downloads flat
            # rather than column-multiindexed; detect by shape, don't assume.
            frame = data.dropna(how="all")
            if not frame.empty and len(symbols) == 1:
                out[symbols[0]] = frame
            return out

        for symbol in symbols:
            if symbol not in data.columns.get_level_values(0):
                continue
            frame = data[symbol].dropna(how="all")
            if not frame.empty and "Close" in frame.columns:
                out[symbol] = frame
        return out

    def fetch_profile(self, symbol: str) -> dict | None:
        try:
            info = yf.Ticker(symbol).get_info() or {}
        except Exception:
            log.debug("Profile fetch failed for %s", symbol, exc_info=True)
            return None

        # Yahoo has flip-flopped between fraction (0.0044) and percent (0.44)
        # for dividendYield across API versions, so a raw value under 1 is
        # ambiguous. The dollar dividendRate against price is unambiguous;
        # prefer deriving from that, else take the raw value as percent
        # (current API behavior).
        rate = _num(info.get("dividendRate") or info.get("trailingAnnualDividendRate"))
        price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
        if rate and price:
            yield_pct = rate / price * 100.0
        else:
            yield_pct = _num(info.get("dividendYield"))

        return {
            "sector": info.get("sector") or None,
            "industry": info.get("industry") or None,
            "country": info.get("country") or None,
            "market_cap": _num(info.get("marketCap")),
            "employees": _num(info.get("fullTimeEmployees")),
            "dividend_yield_pct": yield_pct,
            "pe": _num(info.get("trailingPE")),
            "forward_pe": _num(info.get("forwardPE")),
            "peg": _num(info.get("trailingPegRatio") or info.get("pegRatio")),
            "eps": _num(info.get("trailingEps")),
            "revenue": _num(info.get("totalRevenue")),
            "gross_margin_pct": _pct(info.get("grossMargins")),
            "operating_margin_pct": _pct(info.get("operatingMargins")),
            "profit_margin_pct": _pct(info.get("profitMargins")),
            "debt_to_equity": _num(info.get("debtToEquity")),
            "current_ratio": _num(info.get("currentRatio")),
            "quick_ratio": _num(info.get("quickRatio")),
            "book_value": _num(info.get("bookValue")),
            "price_to_book": _num(info.get("priceToBook")),
            "price_to_sales": _num(info.get("priceToSalesTrailing12Months")),
            "cash": _num(info.get("totalCash")),
            "free_cash_flow": _num(info.get("freeCashflow")),
            "roe_pct": _pct(info.get("returnOnEquity")),
            "roa_pct": _pct(info.get("returnOnAssets")),
            "inst_own_pct": _pct(info.get("heldPercentInstitutions")),
            "insider_own_pct": _pct(info.get("heldPercentInsiders")),
            "short_float_pct": _pct(info.get("shortPercentOfFloat")),
            "float_shares": _num(info.get("floatShares")),
            "shares_outstanding": _num(info.get("sharesOutstanding")),
            "beta_reported": _num(info.get("beta")),
            "recommendation": info.get("recommendationKey") or None,
        }


_PROVIDERS = {"yfinance": YFinanceProvider}
_default_instance: DataProvider | None = None


def get_provider(name: str = "yfinance") -> DataProvider:
    global _default_instance
    if name == "yfinance":
        if _default_instance is None:
            _default_instance = YFinanceProvider()
        return _default_instance
    cls = _PROVIDERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown data provider: {name}")
    return cls()


def register_provider(name: str, cls: type[DataProvider]) -> None:
    """Hook for future backends (Polygon, Finnhub, Alpaca, ...)."""
    _PROVIDERS[name] = cls
