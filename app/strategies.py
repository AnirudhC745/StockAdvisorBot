"""Independent buy/sell signal strategies.

Each strategy inspects a QuoteData snapshot and returns a StrategyReading
describing the current state (e.g. 'oversold', 'bullish', 'buy'). The poller
compares the new state to the last-seen state per (symbol, strategy) and only
raises a notification on a state *transition*, so a strategy that stays
pegged at "oversold" for days doesn't spam a signal every poll cycle.
"""

from dataclasses import dataclass
from typing import Optional

from app.data import QuoteData, rsi, sma

# Strategy identifiers, used as keys for both settings and state tracking.
MOVING_AVERAGE = "moving_average"
RSI = "rsi"
ANALYST = "analyst"

STRATEGY_LABELS = {
    MOVING_AVERAGE: "Moving Average Crossover",
    RSI: "RSI Overbought/Oversold",
    ANALYST: "Analyst Rating / Target Price",
}

# States that should trigger a BUY / SELL notification when newly entered.
BUY_STATES = {"bullish", "oversold", "buy"}
SELL_STATES = {"bearish", "overbought", "sell"}


@dataclass
class StrategyReading:
    strategy: str
    symbol: str
    state: str  # e.g. 'bullish' / 'bearish' / 'neutral' / 'oversold' / ...
    message: str

    @property
    def action(self) -> Optional[str]:
        if self.state in BUY_STATES:
            return "BUY"
        if self.state in SELL_STATES:
            return "SELL"
        return None


def moving_average_crossover(quote: QuoteData, settings: dict) -> Optional[StrategyReading]:
    short_window = settings.get("ma_short_window", 20)
    long_window = settings.get("ma_long_window", 50)

    close = quote.history["Close"]
    if len(close) < long_window + 1:
        return None

    short_sma = sma(close, short_window)
    long_sma = sma(close, long_window)
    if short_sma.isna().iloc[-1] or long_sma.isna().iloc[-1]:
        return None

    is_above = bool(short_sma.iloc[-1] > long_sma.iloc[-1])
    state = "bullish" if is_above else "bearish"
    message = (
        f"{quote.symbol}: {short_window}-day SMA (${short_sma.iloc[-1]:.2f}) is "
        f"{'above' if is_above else 'below'} {long_window}-day SMA "
        f"(${long_sma.iloc[-1]:.2f})"
    )
    return StrategyReading(MOVING_AVERAGE, quote.symbol, state, message)


def rsi_overbought_oversold(quote: QuoteData, settings: dict) -> Optional[StrategyReading]:
    window = settings.get("rsi_window", 14)
    oversold = settings.get("rsi_oversold", 30)
    overbought = settings.get("rsi_overbought", 70)

    close = quote.history["Close"]
    if len(close) < window + 1:
        return None

    rsi_series = rsi(close, window)
    latest = rsi_series.iloc[-1]
    if pd_isna(latest):
        return None

    if latest <= oversold:
        state = "oversold"
    elif latest >= overbought:
        state = "overbought"
    else:
        state = "neutral"

    message = f"{quote.symbol}: RSI({window}) = {latest:.1f}"
    return StrategyReading(RSI, quote.symbol, state, message)


def analyst_target_divergence(quote: QuoteData, settings: dict) -> Optional[StrategyReading]:
    threshold_pct = settings.get("analyst_threshold_pct", 10.0)

    if not quote.target_mean_price or not quote.price:
        return None

    pct_diff = (quote.target_mean_price - quote.price) / quote.price * 100

    if pct_diff >= threshold_pct:
        state = "buy"
    elif pct_diff <= -threshold_pct:
        state = "sell"
    else:
        state = "neutral"

    rec = quote.recommendation_key or "n/a"
    message = (
        f"{quote.symbol}: price ${quote.price:.2f} vs analyst target "
        f"${quote.target_mean_price:.2f} ({pct_diff:+.1f}%), consensus: {rec}"
    )
    return StrategyReading(ANALYST, quote.symbol, state, message)


STRATEGY_FUNCS = {
    MOVING_AVERAGE: moving_average_crossover,
    RSI: rsi_overbought_oversold,
    ANALYST: analyst_target_divergence,
}


def pd_isna(value) -> bool:
    try:
        import math

        return math.isnan(value)
    except (TypeError, ValueError):
        return value is None


def run_all_strategies(quote: QuoteData, settings: dict) -> list[StrategyReading]:
    readings = []
    for func in STRATEGY_FUNCS.values():
        reading = func(quote, settings)
        if reading is not None:
            readings.append(reading)
    return readings
