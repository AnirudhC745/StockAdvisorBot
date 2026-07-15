"""Chart data access via yfinance: multi-timeframe bars and key stats.

Two fetch paths:
  * fetch_bars()        -- cheap, exactly the display period. Used by the
    watchlist grid, compare view, and portfolio (no indicators, no warm-up).
  * fetch_detail_bars() -- the full detail view. For daily timeframes it pulls
    extra "warm-up" history and tags a display_window, so long-lookback
    indicators (SMA200, etc.) are fully populated over the shown range instead
    of being mostly NaN. Indicator math itself is computed in the chart widget
    from these bars, reusing app/screener/indicators.py via app/charts/registry.
"""

import logging

import yfinance as yf

log = logging.getLogger(__name__)

TIMEFRAME_ORDER = ["1m", "5m", "15m", "1h", "1D", "1W", "1M", "3M", "1Y", "5Y"]
DEFAULT_TIMEFRAME = "5m"

# Per timeframe:
#   interval / period   -- yfinance args for the cheap fetch_bars() path.
#   kind                -- "intraday" | "daily" (drives axis/label formatting).
#   warmup_period       -- yfinance period for fetch_detail_bars(): >= period so
#                          indicators warm up on history before the shown window.
#   display_window      -- trailing bars to frame by default in the detail view
#                          (None = show everything fetched). Warm-up bars stay
#                          plotted and pan-reachable; they just start off-frame.
TIMEFRAMES = {
    "1m":  {"interval": "1m",  "period": "1d",  "kind": "intraday", "warmup_period": "1d",  "display_window": None},
    "5m":  {"interval": "5m",  "period": "1d",  "kind": "intraday", "warmup_period": "1d",  "display_window": None},
    "15m": {"interval": "15m", "period": "5d",  "kind": "intraday", "warmup_period": "5d",  "display_window": None},
    "1h":  {"interval": "60m", "period": "5d",  "kind": "intraday", "warmup_period": "5d",  "display_window": None},
    "1D":  {"interval": "5m",  "period": "1d",  "kind": "intraday", "warmup_period": "1d",  "display_window": None},
    "1W":  {"interval": "30m", "period": "5d",  "kind": "intraday", "warmup_period": "5d",  "display_window": None},
    "1M":  {"interval": "1d",  "period": "1mo", "kind": "daily",    "warmup_period": "2y",  "display_window": 21},
    "3M":  {"interval": "1d",  "period": "3mo", "kind": "daily",    "warmup_period": "2y",  "display_window": 63},
    "1Y":  {"interval": "1d",  "period": "1y",  "kind": "daily",    "warmup_period": "2y",  "display_window": 252},
    "5Y":  {"interval": "1wk", "period": "5y",  "kind": "daily",    "warmup_period": "5y",  "display_window": None},
}


class ChartBars:
    def __init__(self, symbol, timeframe, kind, bars, price, prev_close, display_window=None):
        self.symbol = symbol
        self.timeframe = timeframe
        self.kind = kind
        self.bars = bars  # DataFrame, DatetimeIndex, columns Open/High/Low/Close/Volume
        self.price = price
        self.prev_close = prev_close
        # How many trailing bars to frame by default. None = show all. The
        # earlier (warm-up) bars remain in `bars` so indicators are complete.
        self.display_window = display_window

        if price is not None and prev_close:
            self.change_amt = price - prev_close
            self.change_pct = self.change_amt / prev_close * 100
        else:
            self.change_amt = None
            self.change_pct = None


def _fetch_history(ticker, period, interval):
    history = ticker.history(period=period, interval=interval, prepost=False)
    if history.empty:
        return None
    # yfinance indexes bars in the exchange tz (America/New_York); convert to
    # Pacific so axes/tooltips read in the user's timezone.
    if history.index.tz is not None:
        history = history.tz_convert("America/Los_Angeles")
    return history


def _price_and_prev_close(ticker, history):
    price = None
    try:
        price = ticker.fast_info["last_price"]
    except Exception:
        price = None
    if price is None:
        price = float(history["Close"].iloc[-1])

    prev_close = None
    try:
        prev_close = ticker.fast_info["previous_close"]
    except Exception:
        prev_close = None
    if prev_close is None:
        session_dates = history.index.normalize().unique()
        prev_close = float(history["Close"].iloc[0]) if len(session_dates) <= 1 else None
    return price, prev_close


def fetch_bars(symbol: str, timeframe: str) -> "ChartBars | None":
    """Fetch OHLCV bars for a symbol at the given timeframe (cheap path).

    Returns None if the symbol can't be resolved or has no data, rather than
    raising, so a single bad symbol doesn't kill a whole batch.
    """
    try:
        cfg = TIMEFRAMES[timeframe]
        ticker = yf.Ticker(symbol)
        history = _fetch_history(ticker, cfg["period"], cfg["interval"])
        if history is None:
            log.warning("No bar data for %s at timeframe %s", symbol, timeframe)
            return None
        price, prev_close = _price_and_prev_close(ticker, history)
        return ChartBars(symbol, timeframe, cfg["kind"], history, price, prev_close)
    except Exception:
        log.exception("Failed to fetch bars for %s at timeframe %s", symbol, timeframe)
        return None


def fetch_detail_bars(symbol: str, timeframe: str) -> "ChartBars | None":
    """Like fetch_bars(), but pulls warm-up history for daily timeframes and
    tags a display_window, so indicators over long lookbacks are complete over
    the framed range. Returns None on failure (never raises)."""
    try:
        cfg = TIMEFRAMES[timeframe]
        ticker = yf.Ticker(symbol)
        history = _fetch_history(ticker, cfg.get("warmup_period", cfg["period"]), cfg["interval"])
        if history is None:
            log.warning("No detail bar data for %s at timeframe %s", symbol, timeframe)
            return None
        price, prev_close = _price_and_prev_close(ticker, history)
        return ChartBars(symbol, timeframe, cfg["kind"], history, price, prev_close,
                         display_window=cfg.get("display_window"))
    except Exception:
        log.exception("Failed to fetch detail bars for %s at timeframe %s", symbol, timeframe)
        return None


def fetch_key_stats(symbol: str) -> "dict | None":
    """Fetch key statistics for a symbol via yfinance's get_info().

    Returns None only if get_info() itself fails/raises. Otherwise always
    returns a dict, with any missing fields set to None.
    """
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.get_info()
    except Exception:
        log.exception("Failed to fetch key stats for %s", symbol)
        return None

    try:
        return {
            "open": info.get("open") or info.get("regularMarketOpen"),
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
            "prev_close": info.get("previousClose"),
            "week52_low": info.get("fiftyTwoWeekLow"),
            "week52_high": info.get("fiftyTwoWeekHigh"),
            "volume": info.get("volume") or info.get("regularMarketVolume"),
            "avg_volume": info.get("averageVolume"),
            "market_cap": info.get("marketCap"),
            "pe": info.get("trailingPE"),
            "bid": info.get("bid"),
            "ask": info.get("ask"),
        }
    except Exception:
        log.exception("Failed to parse key stats for %s", symbol)
        return None
