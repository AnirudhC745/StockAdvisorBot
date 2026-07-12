"""Suggest trending tickers to watch, using Yahoo Finance's predefined screeners.

Pulls from a few different market screens so suggestions aren't all one
flavor, filters out penny stocks / tiny companies (beginner safety), and
skips anything the user already owns or watches.
"""

import logging

import yfinance as yf

log = logging.getLogger(__name__)

# (screener id, category label, plain-English reason shown to the user)
SCREENS = [
    ("day_gainers", "▲ Big gainer today", "Rising strongly in today's trading"),
    ("most_actives", "◆ Heavily traded", "One of today's most-traded stocks"),
    ("undervalued_large_caps", "◇ Possibly undervalued", "Large company that may be priced below its worth"),
]

# Beginner guardrails: no penny stocks, no tiny companies.
MIN_PRICE = 5.0
MIN_MARKET_CAP = 2_000_000_000


def fetch_suggestions(exclude: set[str], per_category: int = 4) -> list[dict]:
    """Return up to per_category suggestions from each market screen.

    exclude: symbols the user already holds or watches (case-insensitive).
    Raises only if *every* screen fails (e.g. no internet).
    """
    suggestions = []
    seen = {s.upper() for s in exclude}
    failures = 0

    for screen_id, label, blurb in SCREENS:
        try:
            result = yf.screen(screen_id, count=25)
        except Exception:
            log.exception("Screener %s failed", screen_id)
            failures += 1
            continue

        added = 0
        for quote in result.get("quotes", []):
            symbol = (quote.get("symbol") or "").upper()
            price = quote.get("regularMarketPrice")
            market_cap = quote.get("marketCap")
            if not symbol or symbol in seen:
                continue
            if price is None or price < MIN_PRICE:
                continue
            if market_cap is None or market_cap < MIN_MARKET_CAP:
                continue

            suggestions.append(
                {
                    "symbol": symbol,
                    "name": quote.get("shortName") or quote.get("longName") or "",
                    "price": float(price),
                    "change_pct": float(quote.get("regularMarketChangePercent") or 0.0),
                    "category": label,
                    "reason": blurb,
                }
            )
            seen.add(symbol)
            added += 1
            if added >= per_category:
                break

    if not suggestions and failures == len(SCREENS):
        raise RuntimeError("Couldn't reach Yahoo Finance. Check your internet connection and try again.")

    return suggestions
