"""Historical data for backtests: OHLCV bars and replayed news, both cached.

Bars come from yfinance daily history (auto-adjusted for splits/dividends so
indicator math isn't wrecked by split cliffs). News comes from Finnhub's
company-news archive, scored once through the SAME pipeline the live app uses
(relevance filter -> rule-based engine) and bucketed onto the trading day the
article was actually available: published before that day's 4pm ET close
counts for that day, anything later rolls to the next day. The LLM backend is
never used here — a backtest must be deterministic and fast.

Analyst price targets have no free historical archive, so the data report
marks that strategy as skipped rather than leaking today's targets backward.
"""

import datetime
import logging
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import pandas as pd

log = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")
_MARKET_CLOSE = datetime.time(16, 0)

# Process-wide caches. Bars keyed by (symbol, years); news scoring keyed by
# (symbol, importance/confidence gates). Cleared only on app restart.
_BARS_CACHE: dict = {}
_NEWS_CACHE: dict = {}


@dataclass
class DataReport:
    """What the backtest actually had to work with — surfaced in the UI so
    the user can judge how trustworthy the results are."""
    symbols: list = field(default_factory=list)
    missing_symbols: list = field(default_factory=list)
    start: str = ""
    end: str = ""
    news_coverage: dict = field(default_factory=dict)  # symbol -> (start, n_articles)
    news_requested: bool = False
    analyst_requested: bool = False
    warnings: list = field(default_factory=list)

    def build_warnings(self, requested_start: datetime.date):
        if self.missing_symbols:
            self.warnings.append(
                "No price history for: " + ", ".join(self.missing_symbols)
            )
        if self.analyst_requested:
            self.warnings.append(
                "Historical analyst targets unavailable. "
                "Wall Street Target strategy skipped."
            )
        if self.news_requested:
            uncovered = [s for s, (start, n) in self.news_coverage.items() if n == 0]
            partial = [
                f"{s} (from {start})"
                for s, (start, n) in self.news_coverage.items()
                if n > 0 and start and datetime.date.fromisoformat(start) > requested_start
            ]
            if uncovered:
                self.warnings.append(
                    "No historical news found for: " + ", ".join(uncovered)
                )
            if partial:
                self.warnings.append(
                    "News archive only partially covers the period — earlier days "
                    "trade without the news strategy: " + ", ".join(partial)
                )


def fetch_bars(symbol: str, years: float) -> "pd.DataFrame | None":
    """Daily OHLCV, oldest→newest, tz-naive DatetimeIndex. Cached."""
    key = (symbol.upper(), round(years, 2))
    if key in _BARS_CACHE:
        return _BARS_CACHE[key]

    import yfinance as yf  # heavy import stays off the UI thread

    period = "max" if years <= 0 else f"{max(1, int(round(years)))}y"
    try:
        df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
    except Exception:
        log.exception("history fetch failed for %s", symbol)
        return None
    if df is None or df.empty or "Close" not in df:
        return None
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    _BARS_CACHE[key] = df
    return df


def effective_trading_date(published: datetime.datetime) -> datetime.date:
    """The first day an article could have influenced a trade: its ET date if
    it hit before the 4pm close, otherwise the next calendar day. (The engine
    later snaps this onto the next actual trading day.)"""
    et = published.astimezone(_ET)
    date = et.date()
    if et.time() > _MARKET_CLOSE:
        date += datetime.timedelta(days=1)
    return date


def fetch_news_signals(
    symbol: str,
    api_key: str,
    start: datetime.date,
    end: datetime.date,
    settings: dict,
) -> tuple[dict, tuple]:
    """Replay the news archive into {trading-date -> daily news verdict}.

    Each day's verdict is produced by the app's real pipeline — relevance
    filter, then the rule-based engine — run only on articles published up to
    that day's close. Returns ({date: {...}}, (coverage_start_iso, n_kept)).
    """
    gates = (settings.get("news_min_importance", 70),
             settings.get("news_min_confidence", 75))
    cache_key = (symbol.upper(), start.isoformat(), end.isoformat(), gates)
    if cache_key in _NEWS_CACHE:
        return _NEWS_CACHE[cache_key]

    from app import news_relevance
    from app.news_data import fetch_company_name, fetch_company_news
    from app.news_engine import analyze_articles

    lookback = (datetime.date.today() - start).days + 1
    articles = fetch_company_news(symbol, api_key, lookback_days=lookback)
    company = fetch_company_name(symbol, api_key) if articles else ""
    articles = news_relevance.filter_articles(articles, symbol, company,
                                              settings=settings)
    articles = [a for a in articles if a.published.date() <= end]

    by_day: dict = {}
    for article in articles:
        by_day.setdefault(effective_trading_date(article.published), []).append(article)

    signals: dict = {}
    for day, day_articles in by_day.items():
        day_signals = analyze_articles(day_articles, settings)
        if not day_signals:
            continue
        top = day_signals[0]  # analyze_articles sorts by importance desc
        signals[day] = {
            "signal": top.signal,          # BUY / SELL / HOLD
            "importance": top.importance,
            "confidence": top.confidence,
            "event_type": top.event_type,
            "headline": top.headline,
        }

    coverage_start = min((a.published.date() for a in articles), default=None)
    coverage = (coverage_start.isoformat() if coverage_start else "", len(articles))
    result = (signals, coverage)
    _NEWS_CACHE[cache_key] = result
    return result


def clear_caches():
    _BARS_CACHE.clear()
    _NEWS_CACHE.clear()
