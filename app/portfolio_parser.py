"""Turn OCR observations of a brokerage screenshot into holding rows.

Brokerage layouts vary wildly, so this is heuristic: group text into visual
rows, find a ticker-looking token in each row, and treat the numbers that
follow as shares / avg cost. Results always go through a user-facing review
dialog before touching the portfolio.
"""

import re

# Tokens that look like tickers but are almost certainly table headers / UI chrome.
NOT_TICKERS = {
    "ALL", "AVG", "BUY", "CASH", "CLOSE", "COST", "DAY", "EQUITY", "ETFS",
    "GAIN", "HIGH", "HOLDINGS", "LAST", "LOSS", "LOW", "MARKET", "NAME",
    "NET", "OPEN", "PRICE", "QTY", "RETURN", "SELL", "SHARES", "STOCK",
    "STOCKS", "SYMBOL", "TODAY", "TOTAL", "TREND", "USD", "VALUE", "YTD",
    # Common company-name suffixes -- these ride along in the same row as a
    # real ticker (e.g. "AXT INC", "RACKSPACE TECHNOLOGY INC COM") and would
    # otherwise get grabbed as the ticker themselves since they're short and
    # all-caps.
    "INC", "CORP", "CORPORATION", "CO", "COM", "LTD", "LLC", "PLC", "GROUP",
    "HOLDINGS", "TECH", "CLASS",
}

TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:\.[A-Z])?$")
NUMBER_RE = re.compile(r"[-+]?\$?\d[\d,]*\.?\d*%?")

# Superscript footnote markers (Robinhood-style "--²" disclosure references)
# and stray asterisks/daggers that Vision sometimes fuses onto the end of an
# otherwise-clean token. Stripped before matching so e.g. "1²" reads as "1"
# instead of failing to match any pattern and silently vanishing.
_FOOTNOTE_RE = re.compile(r"[²³¹⁰⁴-⁹†‡*]+$")


def _to_number(token: str) -> float | None:
    """Parse '$1,234.56' -> 1234.56. Percentages don't count as data columns."""
    if token.endswith("%"):
        return None
    cleaned = token.replace("$", "").replace(",", "").replace("+", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def group_into_rows(observations: list[dict]) -> list[list[dict]]:
    """Cluster OCR observations into visual rows by vertical position."""
    remaining = sorted(observations, key=lambda o: -o["y"])
    rows = []
    while remaining:
        anchor = remaining.pop(0)
        row = [anchor]
        tolerance = max(anchor["h"] * 0.6, 0.008)
        rest = []
        for obs in remaining:
            if abs(obs["y"] - anchor["y"]) <= tolerance:
                row.append(obs)
            else:
                rest.append(obs)
        remaining = rest
        rows.append(sorted(row, key=lambda o: o["x"]))
    return rows


def extract_holdings(observations: list[dict]) -> list[dict]:
    """Extract {symbol, shares, avg_cost} candidates from OCR observations."""
    holdings = []
    seen = set()

    for row in group_into_rows(observations):
        tokens = []
        for obs in row:
            tokens.extend(obs["text"].replace("|", " ").split())

        symbol = None
        numbers = []  # (value, looks_like_price) in reading order
        for token in tokens:
            bare = _FOOTNOTE_RE.sub("", token.strip(":;,()"))
            if symbol is None and TICKER_RE.match(bare) and bare not in NOT_TICKERS:
                symbol = bare
                continue
            if symbol is not None:
                value = _to_number(bare) if NUMBER_RE.fullmatch(bare) else None
                if value is not None and value >= 0:
                    numbers.append((value, "$" in bare))

        if symbol is None or symbol in seen or not numbers:
            continue

        # Watchlist/position rows are often much wider than a simple
        # "Shares | Avg Cost" table -- last price, day change, equity value,
        # % return, and a 52-week range can all land before or after the
        # real share count. Shares are never shown with a "$" prefix, so skip
        # past any leading priced columns to find the first plain number and
        # use that as the share count, regardless of how many price-like
        # numbers came before it.
        shares_idx = next((i for i, (_, is_dollar) in enumerate(numbers) if not is_dollar), None)

        if shares_idx is None:
            # Every number in the row is $-prefixed -- likely just a price/
            # watchlist snapshot with no position data yet.
            shares = 0.0
            avg_cost = numbers[0][0]
        else:
            shares = numbers[shares_idx][0]
            avg_cost = 0.0
            if shares_idx + 1 < len(numbers):
                next_value, next_is_dollar = numbers[shares_idx + 1]
                # Only trust the very next number as avg cost when it's
                # unambiguous: a plain number right after shares (the classic
                # "Shares  Avg Cost" layout) or the sole number left in the
                # row. Otherwise it's more likely an unrelated column further
                # down the row (52-week range, equity, ...) and guessing
                # wrong would silently corrupt cost-basis math -- better to
                # leave it blank for the review dialog.
                if not next_is_dollar or shares_idx + 2 == len(numbers):
                    avg_cost = next_value

        # An implausibly huge share count is probably a misread.
        if shares > 1_000_000:
            continue

        seen.add(symbol)
        holdings.append({"symbol": symbol, "shares": shares, "avg_cost": avg_cost})

    # A symbol with no share count that's an exact prefix of another
    # extracted symbol is almost always a fragment of the company name
    # riding along in its own row (e.g. "AXT" from "AXT INC" sitting right
    # next to the real ticker "AXTI"), not a second distinct holding.
    all_symbols = {h["symbol"] for h in holdings}
    holdings = [
        h
        for h in holdings
        if h["shares"] > 0
        or not any(other != h["symbol"] and other.startswith(h["symbol"]) for other in all_symbols)
    ]

    return holdings
