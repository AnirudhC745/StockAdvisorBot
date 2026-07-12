"""Market-wide buy discovery: find stocks worth buying that you don't watch.

The watchlist news scan answers "what's happening to MY stocks?"; this module
answers "what should I be looking at?". Pipeline per scan:

  1. Pull Finnhub's market-wide news feeds (general + merger — 2 API calls).
  2. Map each article to companies via the relevance filter's alias
     dictionary (the feed's own `related` field is almost always empty).
  3. Per candidate company: relevance-gate the articles (is it actually ABOUT
     them?), then score through the same news engine as the watchlist scan.
  4. Keep strong BUY signals for symbols OUTSIDE holdings/watchlist (those
     are already covered by the News tab), enrich with a live quote and
     analyst-target upside, and hand back ranked discovery records.

Every record carries the reason to buy (event type + engine reasoning +
headline), the importance rating, and the confidence score, so a notification
can justify itself.
"""

import dataclasses
import logging
import re

from app import news_analyzer, news_relevance
from app.news_data import fetch_company_name, fetch_market_news
from app.storage import watchlist_symbols

log = logging.getLogger(__name__)

_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,5}$")
_MAX_CANDIDATES = 15  # quote-enrichment cap per scan (one yfinance call each)


def discover_buys(state: dict, status=None) -> list[dict]:
    """One discovery pass. Returns ranked records, strongest first."""
    settings = state.get("settings", {})
    api_key = state.get("finnhub_api_key", "")
    if not api_key:
        return []

    exclude = {h["symbol"] for h in state.get("holdings", [])}
    exclude |= set(watchlist_symbols(state))

    if status:
        status("Fetching market news…")
    articles = fetch_market_news(api_key)
    if not articles:
        return []

    # --- map articles to candidate companies -------------------------------
    candidates: dict[str, list] = {}
    for article in articles:
        text = f"{article.headline}\n{article.summary}"
        for company in news_relevance.extract_companies(text):
            # Only dictionary-known tickers; heuristic names aren't tradeable.
            if not _TICKER_RE.match(company):
                continue
            if company in exclude:
                continue
            tagged = dataclasses.replace(article, symbol=company)
            candidates.setdefault(company, []).append(tagged)

    # --- relevance-gate + score each candidate ------------------------------
    company_names = state.get("company_names", {})
    records = []
    for symbol, symbol_articles in sorted(candidates.items()):
        if status:
            status(f"Scoring {symbol}…")
        if symbol not in company_names:
            company_names[symbol] = fetch_company_name(symbol, api_key)
        kept = news_relevance.filter_articles(
            symbol_articles, symbol, company_names[symbol], settings=settings
        )
        if not kept:
            continue
        signals, _backend = news_analyzer.analyze(kept, settings)
        for sig in signals:
            if sig.signal != "BUY":
                continue
            records.append({
                "symbol": symbol,
                "company": company_names[symbol] or symbol,
                "signal": "BUY",
                "importance": sig.importance,
                "confidence": sig.confidence,
                "event_type": sig.event_type,
                "reasoning": sig.reasoning,
                "headline": sig.headline,
                "url": sig.url,
                "source": sig.source,
                "published": sig.published.isoformat(),
                "timestamp": sig.published.isoformat(),
            })

    records.sort(key=lambda r: r["importance"], reverse=True)
    records = records[:_MAX_CANDIDATES]

    # --- enrich the survivors with a live quote ------------------------------
    for rec in records:
        if status:
            status(f"Quoting {rec['symbol']}…")
        _enrich_quote(rec)
    return records


def _enrich_quote(rec: dict):
    """Attach price, day change, and analyst-target upside (live data — this
    is a *current* buy idea, not a backtest, so today's quote is the point)."""
    from app.data import fetch_quote

    rec.setdefault("price", None)
    rec.setdefault("change_pct", None)
    rec.setdefault("analyst_upside_pct", None)
    rec.setdefault("recommendation", "")
    try:
        quote = fetch_quote(rec["symbol"], history_period="5d")
    except Exception:  # noqa: BLE001 - enrichment must never kill a scan
        log.exception("quote enrichment failed for %s", rec["symbol"])
        return
    if quote is None:
        return
    rec["price"] = quote.price
    closes = quote.history["Close"]
    if len(closes) >= 2 and closes.iloc[-2]:
        rec["change_pct"] = (float(closes.iloc[-1]) / float(closes.iloc[-2]) - 1) * 100
    if quote.target_mean_price and quote.price:
        rec["analyst_upside_pct"] = (quote.target_mean_price / quote.price - 1) * 100
    rec["recommendation"] = quote.recommendation_key or ""


def dedupe_key(rec: dict) -> str:
    """Stable per-story key so one discovery never re-notifies every cycle."""
    return f"{rec['symbol']}:{rec['event_type']}:{rec['headline'][:60].lower()}"
