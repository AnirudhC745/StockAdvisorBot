"""Finnhub news access for the news-signal engine.

Uses only the stdlib (urllib) so it adds no dependency. Every public call is
defensive: on a missing key, network error, rate limit, or bad payload it
logs and returns an empty list rather than raising, so one failed symbol
never kills a scan cycle (mirroring app.data.fetch_quote's convention).
"""

import datetime
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

log = logging.getLogger(__name__)

_BASE = "https://finnhub.io/api/v1"
_TIMEOUT = 12


@dataclass
class Article:
    """One normalized news article from Finnhub."""

    id: str
    symbol: str
    headline: str
    summary: str
    source: str
    url: str
    published: datetime.datetime  # timezone-aware UTC

    @property
    def text(self) -> str:
        """Headline + summary, lowercased -- what the rule engine scans."""
        return f"{self.headline}\n{self.summary}".lower()


def _get(path: str, params: dict) -> "list | dict | None":
    url = f"{_BASE}/{path}?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "StockAdvisorBot/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # 401 = bad/missing key, 429 = rate limited -- both worth a clear log.
        log.warning("Finnhub %s failed: HTTP %s", path, exc.code)
        return None
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
        log.exception("Finnhub %s request failed", path)
        return None


def fetch_company_news(
    symbol: str, api_key: str, lookback_days: int = 7
) -> list[Article]:
    """Fetch recent company news for one symbol, newest first.

    Returns [] on any error (no key, network failure, rate limit, empty).
    """
    if not api_key:
        log.warning("No Finnhub API key configured; skipping news for %s", symbol)
        return []

    today = datetime.date.today()
    frm = today - datetime.timedelta(days=max(1, lookback_days))
    raw = _get(
        "company-news",
        {
            "symbol": symbol.upper(),
            "from": frm.isoformat(),
            "to": today.isoformat(),
            "token": api_key,
        },
    )
    if not isinstance(raw, list):
        return []

    articles = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        headline = (item.get("headline") or "").strip()
        if not headline:
            continue
        ts = item.get("datetime")
        try:
            published = datetime.datetime.fromtimestamp(
                float(ts), tz=datetime.timezone.utc
            )
        except (TypeError, ValueError):
            published = datetime.datetime.now(tz=datetime.timezone.utc)
        articles.append(
            Article(
                id=str(item.get("id") or item.get("url") or headline),
                symbol=symbol.upper(),
                headline=headline,
                summary=(item.get("summary") or "").strip(),
                source=(item.get("source") or "").strip(),
                url=(item.get("url") or "").strip(),
                published=published,
            )
        )

    articles.sort(key=lambda a: a.published, reverse=True)
    return articles


def fetch_market_news(api_key: str, categories=("general", "merger")) -> list[Article]:
    """Market-wide news (not tied to any symbol) for the discovery scanner.

    Finnhub's /news feed rarely fills its `related` field, so articles are
    returned with symbol="" — the discovery engine maps each article to
    companies itself. Deduped by article id across categories.
    """
    if not api_key:
        return []
    articles: list[Article] = []
    seen_ids = set()
    for category in categories:
        raw = _get("news", {"category": category, "token": api_key})
        if not isinstance(raw, list):
            continue
        for item in raw:
            if not isinstance(item, dict):
                continue
            headline = (item.get("headline") or "").strip()
            art_id = str(item.get("id") or item.get("url") or headline)
            if not headline or art_id in seen_ids:
                continue
            seen_ids.add(art_id)
            ts = item.get("datetime")
            try:
                published = datetime.datetime.fromtimestamp(
                    float(ts), tz=datetime.timezone.utc
                )
            except (TypeError, ValueError):
                published = datetime.datetime.now(tz=datetime.timezone.utc)
            articles.append(
                Article(
                    id=art_id,
                    symbol="",
                    headline=headline,
                    summary=(item.get("summary") or "").strip(),
                    source=(item.get("source") or "").strip(),
                    url=(item.get("url") or "").strip(),
                    published=published,
                )
            )
    articles.sort(key=lambda a: a.published, reverse=True)
    return articles


def fetch_company_name(symbol: str, api_key: str) -> str:
    """Official company name for a ticker, via Finnhub /stock/profile2.

    Feeds the relevance filter's alias matching for tickers outside its
    built-in dictionary. Returns "" on any failure; callers cache results in
    state["company_names"] so this is at most one request per new symbol.
    """
    if not api_key:
        return ""
    raw = _get("stock/profile2", {"symbol": symbol.upper(), "token": api_key})
    if isinstance(raw, dict):
        return (raw.get("name") or "").strip()
    return ""


def verify_api_key(api_key: str) -> bool:
    """Cheap connectivity/auth check used by the Settings tab."""
    if not api_key:
        return False
    result = _get("quote", {"symbol": "AAPL", "token": api_key})
    return isinstance(result, dict) and "c" in result
