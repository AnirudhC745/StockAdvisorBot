"""Chart data access via yfinance: multi-timeframe bars, key stats, chart indicators."""

import logging

import numpy as np
import pandas as pd
import yfinance as yf

from app.data import sma  # reuse, do not redefine

log = logging.getLogger(__name__)

TIMEFRAME_ORDER = ["1m", "5m", "15m", "1h", "1D", "1W", "1M", "3M", "1Y", "5Y"]
DEFAULT_TIMEFRAME = "5m"

TIMEFRAMES = {
    "1m":  {"interval": "1m",  "period": "1d",  "kind": "intraday"},
    "5m":  {"interval": "5m",  "period": "1d",  "kind": "intraday"},
    "15m": {"interval": "15m", "period": "5d",  "kind": "intraday"},
    "1h":  {"interval": "60m", "period": "5d",  "kind": "intraday"},
    "1D":  {"interval": "5m",  "period": "1d",  "kind": "intraday"},
    "1W":  {"interval": "30m", "period": "5d",  "kind": "intraday"},
    "1M":  {"interval": "1d",  "period": "1mo", "kind": "daily"},
    "3M":  {"interval": "1d",  "period": "3mo", "kind": "daily"},
    "1Y":  {"interval": "1d",  "period": "1y",  "kind": "daily"},
    "5Y":  {"interval": "1wk", "period": "5y",  "kind": "daily"},
}


class ChartBars:
    def __init__(self, symbol, timeframe, kind, bars, price, prev_close):
        self.symbol = symbol
        self.timeframe = timeframe
        self.kind = kind
        self.bars = bars  # DataFrame, DatetimeIndex, columns Open/High/Low/Close/Volume
        self.price = price
        self.prev_close = prev_close

        if price is not None and prev_close:
            self.change_amt = price - prev_close
            self.change_pct = self.change_amt / prev_close * 100
        else:
            self.change_amt = None
            self.change_pct = None


def fetch_bars(symbol: str, timeframe: str) -> "ChartBars | None":
    """Fetch OHLCV bars for a symbol at the given timeframe.

    Returns None if the symbol can't be resolved or has no data, rather than
    raising, so a single bad symbol doesn't kill a whole batch.
    """
    try:
        cfg = TIMEFRAMES[timeframe]

        ticker = yf.Ticker(symbol)
        history = ticker.history(
            period=cfg["period"], interval=cfg["interval"], prepost=False
        )
        if history.empty:
            log.warning("No bar data for %s at timeframe %s", symbol, timeframe)
            return None

        # yfinance returns bars indexed in the exchange's local timezone
        # (America/New_York) -- convert to Pacific so chart axes/tooltips
        # read in the user's timezone regardless of the exchange's.
        if history.index.tz is not None:
            history = history.tz_convert("America/Los_Angeles")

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
            if len(session_dates) <= 1:
                prev_close = float(history["Close"].iloc[0])
            else:
                prev_close = None

        return ChartBars(
            symbol=symbol,
            timeframe=timeframe,
            kind=cfg["kind"],
            bars=history,
            price=price,
            prev_close=prev_close,
        )
    except Exception:
        log.exception("Failed to fetch bars for %s at timeframe %s", symbol, timeframe)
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


def vwap(bars: pd.DataFrame) -> pd.Series:
    typical = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    cum_vol = bars["Volume"].cumsum()
    cum_vol_safe = cum_vol.replace(0, np.nan)
    return (typical * bars["Volume"]).cumsum() / cum_vol_safe


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()
