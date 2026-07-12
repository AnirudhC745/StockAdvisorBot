"""Market data access via yfinance, plus indicator calculations."""

import logging

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)


class QuoteData:
    def __init__(self, symbol, price, history, target_mean_price, recommendation_key):
        self.symbol = symbol
        self.price = price
        self.history = history  # DataFrame with 'Close' column, daily bars
        self.target_mean_price = target_mean_price
        self.recommendation_key = recommendation_key


def fetch_quote(symbol, history_period="6mo"):
    """Fetch current price, daily history, and analyst data for one symbol.

    Returns None if the symbol can't be resolved (e.g. typo) rather than raising,
    so a single bad symbol in a portfolio doesn't kill a whole poll cycle.
    """
    try:
        ticker = yf.Ticker(symbol)
        history = ticker.history(period=history_period)
        if history.empty:
            log.warning("No price history for %s", symbol)
            return None

        info = ticker.get_info()
        price = info.get("currentPrice") or float(history["Close"].iloc[-1])

        return QuoteData(
            symbol=symbol,
            price=price,
            history=history,
            target_mean_price=info.get("targetMeanPrice"),
            recommendation_key=info.get("recommendationKey"),
        )
    except Exception:
        log.exception("Failed to fetch quote for %s", symbol)
        return None


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(100)  # zero avg_loss means all gains -> RSI 100
