"""The scannable ticker universe: NYSE + NASDAQ + AMEX common stocks.

Symbol lists come from Nasdaq Trader's public symbol directory (covers every
US-listed issue, refreshed nightly by Nasdaq). We cache the parsed universe in
the app-support dir and only re-download when the cache is older than
UNIVERSE_TTL_DAYS, so launches never wait on the network.
"""

import json
import logging
import re
import time

import requests

from app.storage import APP_SUPPORT_DIR

log = logging.getLogger(__name__)

SCREENER_DIR = APP_SUPPORT_DIR / "screener"
UNIVERSE_FILE = SCREENER_DIR / "universe.json"
UNIVERSE_TTL_DAYS = 7

_NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
_OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

# otherlisted.txt exchange codes we keep. P (Arca) and Z (BATS) list almost
# exclusively ETFs, so they're skipped even before the ETF flag check.
_EXCHANGE_CODES = {"N": "NYSE", "A": "AMEX"}

# Security-name fragments that mark non-common-stock issues the screener
# shouldn't scan (they'd only slow the batch downloads and pollute results).
_NAME_EXCLUDES = re.compile(
    r"\b(warrant|warrants|right|rights|unit|units|preferred|preference|"
    r"depositary|debenture|notes? due|%)", re.IGNORECASE
)

# Small built-in fallback so the tab still functions on a fresh install with
# no network: the mega-caps people most expect to see.
_FALLBACK = [
    ("AAPL", "Apple Inc.", "NASDAQ"), ("MSFT", "Microsoft Corp.", "NASDAQ"),
    ("GOOGL", "Alphabet Inc.", "NASDAQ"), ("AMZN", "Amazon.com Inc.", "NASDAQ"),
    ("NVDA", "NVIDIA Corp.", "NASDAQ"), ("META", "Meta Platforms Inc.", "NASDAQ"),
    ("TSLA", "Tesla Inc.", "NASDAQ"), ("AVGO", "Broadcom Inc.", "NASDAQ"),
    ("BRK-B", "Berkshire Hathaway Inc.", "NYSE"), ("JPM", "JPMorgan Chase & Co.", "NYSE"),
    ("V", "Visa Inc.", "NYSE"), ("UNH", "UnitedHealth Group Inc.", "NYSE"),
    ("XOM", "Exxon Mobil Corp.", "NYSE"), ("WMT", "Walmart Inc.", "NYSE"),
    ("JNJ", "Johnson & Johnson", "NYSE"), ("PG", "Procter & Gamble Co.", "NYSE"),
]


def _to_yahoo_symbol(symbol: str) -> str:
    """Nasdaq Trader uses dots for share classes (BRK.B); Yahoo uses dashes."""
    return symbol.strip().replace(".", "-")


def _clean_name(name: str) -> str:
    """Drop the boilerplate issue-type tail from a security name."""
    for tail in (" Common Stock", " Class A", " Class B", " Class C",
                 " Ordinary Shares", " Common Shares"):
        idx = name.find(tail)
        if idx > 0:
            name = name[:idx]
    return name.strip().rstrip(",-")


def _keep(symbol: str, name: str, etf: str, test: str) -> bool:
    if test == "Y" or etf == "Y":
        return False
    if not symbol or len(symbol) > 5:
        return False
    # $ marks preferred series; symbols that are all class/when-issued suffixes
    # aren't real common stock either.
    if "$" in symbol or "=" in symbol:
        return False
    if _NAME_EXCLUDES.search(name):
        return False
    return True


def _parse_nasdaq(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split("|")
        if len(parts) < 8 or parts[0].startswith("File Creation"):
            continue
        symbol, name, _cat, test, _fin, _lot, etf, _next = parts[:8]
        if _keep(symbol, name, etf, test):
            rows.append({"symbol": _to_yahoo_symbol(symbol),
                         "name": _clean_name(name), "exchange": "NASDAQ"})
    return rows


def _parse_other(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split("|")
        if len(parts) < 8 or parts[0].startswith("File Creation"):
            continue
        symbol, name, exch, _cqs, etf, _lot, test, _nas = parts[:8]
        exchange = _EXCHANGE_CODES.get(exch)
        if exchange and _keep(symbol, name, etf, test):
            rows.append({"symbol": _to_yahoo_symbol(symbol),
                         "name": _clean_name(name), "exchange": exchange})
    return rows


def _download() -> list[dict]:
    rows = []
    for url, parser in ((_NASDAQ_URL, _parse_nasdaq), (_OTHER_URL, _parse_other)):
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        rows.extend(parser(resp.text))
    # De-dupe (a symbol should only appear on one list, but be safe).
    seen, unique = set(), []
    for row in rows:
        if row["symbol"] not in seen:
            seen.add(row["symbol"])
            unique.append(row)
    unique.sort(key=lambda r: r["symbol"])
    return unique


def load_universe(force_refresh: bool = False) -> list[dict]:
    """Return the ticker universe as [{symbol, name, exchange}, ...].

    Serves the local cache when fresh; downloads and re-caches when stale or
    missing; falls back to the stale cache (then the built-in list) if the
    download fails, so the screener always has *something* to scan.
    """
    cached = None
    if UNIVERSE_FILE.exists():
        try:
            with open(UNIVERSE_FILE) as f:
                cached = json.load(f)
        except Exception:
            log.exception("Unreadable universe cache; will re-download")

    if cached and not force_refresh:
        age_days = (time.time() - cached.get("fetched_at", 0)) / 86400
        if age_days < UNIVERSE_TTL_DAYS:
            return cached["tickers"]

    try:
        tickers = _download()
        SCREENER_DIR.mkdir(parents=True, exist_ok=True)
        tmp = UNIVERSE_FILE.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump({"fetched_at": time.time(), "tickers": tickers}, f)
        tmp.replace(UNIVERSE_FILE)
        log.info("Universe refreshed: %d tickers", len(tickers))
        return tickers
    except Exception:
        log.exception("Universe download failed")
        if cached:
            return cached["tickers"]
        return [{"symbol": s, "name": n, "exchange": e} for s, n, e in _FALLBACK]
