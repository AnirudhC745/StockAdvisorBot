"""yfinance adapter — the platform's default (and free) market-data source.

This is the vetted fetch logic MOVED here from app/screener/providers.py
(which now re-exports from this module): batch chunk-friendly downloads, the
flat-vs-multiindex column quirk, the dividendYield fraction-vs-percent
ambiguity fix. Capabilities advertised are exactly what's implemented today;
FUNDAMENTALS/EARNINGS/OPTIONS_CHAIN get added in Milestones 10-11 when their
fetchers land — never before.
"""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

from app.intel.core.types import Capability, Timeframe
from app.intel.data.providers.base import (
    HISTORY_PERIOD,
    MarketDataProvider,
    num,
    pct,
    provider_classes,
)

log = logging.getLogger(__name__)

_INTERVALS = {Timeframe.DAILY: "1d", Timeframe.WEEKLY: "1wk"}


@provider_classes.add(key="yfinance")
class YFinanceProvider(MarketDataProvider):
    name = "yfinance"

    #: yf.download handles its own thread pool per call; chunking bounds
    #: memory and gives the scanner natural progress/cancel points.
    chunk_size = 200

    def capabilities(self) -> Capability:
        return (Capability.DAILY_BARS | Capability.INTRADAY_BARS
                | Capability.PROFILES | Capability.EARNINGS
                | Capability.OPTIONS_CHAIN)

    def fetch_bars(self, symbols: list[str], timeframe: Timeframe = Timeframe.DAILY,
                   period: str = HISTORY_PERIOD) -> dict[str, pd.DataFrame]:
        if not symbols:
            return {}
        try:
            data = yf.download(
                tickers=list(symbols),
                period=period,
                interval=_INTERVALS.get(timeframe, "1d"),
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
        rate = num(info.get("dividendRate") or info.get("trailingAnnualDividendRate"))
        price = num(info.get("currentPrice") or info.get("regularMarketPrice"))
        if rate and price:
            yield_pct = rate / price * 100.0
        else:
            yield_pct = num(info.get("dividendYield"))

        return {
            "sector": info.get("sector") or None,
            "industry": info.get("industry") or None,
            "country": info.get("country") or None,
            "market_cap": num(info.get("marketCap")),
            "employees": num(info.get("fullTimeEmployees")),
            "dividend_yield_pct": yield_pct,
            "pe": num(info.get("trailingPE")),
            "forward_pe": num(info.get("forwardPE")),
            "peg": num(info.get("trailingPegRatio") or info.get("pegRatio")),
            "eps": num(info.get("trailingEps")),
            "revenue": num(info.get("totalRevenue")),
            "gross_margin_pct": pct(info.get("grossMargins")),
            "operating_margin_pct": pct(info.get("operatingMargins")),
            "profit_margin_pct": pct(info.get("profitMargins")),
            "debt_to_equity": num(info.get("debtToEquity")),
            "current_ratio": num(info.get("currentRatio")),
            "quick_ratio": num(info.get("quickRatio")),
            "book_value": num(info.get("bookValue")),
            "price_to_book": num(info.get("priceToBook")),
            "price_to_sales": num(info.get("priceToSalesTrailing12Months")),
            "cash": num(info.get("totalCash")),
            "free_cash_flow": num(info.get("freeCashflow")),
            "roe_pct": pct(info.get("returnOnEquity")),
            "roa_pct": pct(info.get("returnOnAssets")),
            "inst_own_pct": pct(info.get("heldPercentInstitutions")),
            "insider_own_pct": pct(info.get("heldPercentInsiders")),
            "short_float_pct": pct(info.get("shortPercentOfFloat")),
            "float_shares": num(info.get("floatShares")),
            "shares_outstanding": num(info.get("sharesOutstanding")),
            "beta_reported": num(info.get("beta")),
            "recommendation": info.get("recommendationKey") or None,
            "revenue_growth_pct": pct(info.get("revenueGrowth")),
            "earnings_growth_pct": pct(info.get("earningsGrowth")),
        }

    def fetch_earnings(self, symbol: str) -> dict | None:
        try:
            frame = yf.Ticker(symbol).get_earnings_dates(limit=12)
        except Exception:
            log.debug("Earnings fetch failed for %s", symbol, exc_info=True)
            return None
        if frame is None or frame.empty:
            return None
        surprise_col = next((c for c in frame.columns if "surprise" in c.lower()),
                            None)
        now = pd.Timestamp.now(tz=frame.index.tz) if frame.index.tz is not None \
            else pd.Timestamp.now()
        future = [ts for ts in frame.index if ts > now]
        surprises = []
        if surprise_col is not None:
            past = frame[frame.index <= now]
            for ts, value in past[surprise_col].dropna().items():
                surprises.append({"date": ts.isoformat(),
                                  "surprise_pct": float(value)})
            surprises.sort(key=lambda r: r["date"], reverse=True)
        return {"next_report": min(future).isoformat() if future else None,
                "surprises": surprises}

    #: Skip expiries closer than this — sub-week chains are gamma noise and
    #: their IVs don't represent positioning.
    MIN_CHAIN_DTE_DAYS = 7.0

    def fetch_options_chain(self, symbol: str) -> dict | None:
        """Chain SNAPSHOT for the nearest expiry >= MIN_CHAIN_DTE_DAYS out
        (falls back to the last listed expiry if none qualify). None on any
        failure or if the symbol lists no options — never fabricated."""
        try:
            ticker = yf.Ticker(symbol)
            expiries = list(ticker.options or ())
        except Exception:
            log.debug("Options expiries fetch failed for %s", symbol,
                      exc_info=True)
            return None
        if not expiries:
            return None

        now = pd.Timestamp.now()
        chosen = None
        chosen_dte = None
        for expiry in expiries:
            try:
                dte = (pd.Timestamp(expiry) - now).total_seconds() / 86400.0
            except (TypeError, ValueError):
                continue
            if dte >= self.MIN_CHAIN_DTE_DAYS:
                chosen, chosen_dte = expiry, dte
                break
        if chosen is None:
            return None

        try:
            chain = ticker.option_chain(chosen)
        except Exception:
            log.debug("Option chain fetch failed for %s %s", symbol, chosen,
                      exc_info=True)
            return None

        def rows(frame) -> list[dict]:
            if frame is None or getattr(frame, "empty", True):
                return []
            out = []
            for record in frame.to_dict("records"):
                out.append({
                    "strike": num(record.get("strike")),
                    "iv": num(record.get("impliedVolatility")),
                    "oi": num(record.get("openInterest")),
                    "bid": num(record.get("bid")),
                    "ask": num(record.get("ask")),
                    "volume": num(record.get("volume")),
                })
            return out

        return {"expiry": str(chosen), "days_to_expiry": float(chosen_dte),
                "calls": rows(chain.calls), "puts": rows(chain.puts)}
