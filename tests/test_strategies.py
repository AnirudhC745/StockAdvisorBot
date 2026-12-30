import numpy as np
import pandas as pd
import pytest

from app.data import QuoteData, rsi, sma
from app.strategies import (
    ANALYST,
    MOVING_AVERAGE,
    RSI,
    StrategyReading,
    analyst_target_divergence,
    moving_average_crossover,
    rsi_overbought_oversold,
    run_all_strategies,
)


def _quote_from_closes(closes, symbol="AAPL", target=None, rec=None):
    df = pd.DataFrame({"Close": closes})
    return QuoteData(
        symbol=symbol,
        price=float(closes[-1]),
        history=df,
        target_mean_price=target,
        recommendation_key=rec,
    )


def test_sma_and_rsi_basic():
    s = pd.Series([10.0, 12.0, 14.0, 16.0, 18.0])
    out_sma = sma(s, 3)
    assert np.isnan(out_sma.iloc[1])
    assert out_sma.iloc[-1] == pytest.approx(16.0)

    rising = pd.Series([float(i) for i in range(1, 30)])
    assert rsi(rising, window=14).iloc[-1] == pytest.approx(100.0)


def test_strategy_reading_action_mapping():
    assert StrategyReading(MOVING_AVERAGE, "AAPL", "bullish", "").action == "BUY"
    assert StrategyReading(RSI, "AAPL", "oversold", "").action == "BUY"
    assert StrategyReading(ANALYST, "AAPL", "buy", "").action == "BUY"
    assert StrategyReading(MOVING_AVERAGE, "AAPL", "bearish", "").action == "SELL"
    assert StrategyReading(RSI, "AAPL", "overbought", "").action == "SELL"
    assert StrategyReading(ANALYST, "AAPL", "sell", "").action == "SELL"
    assert StrategyReading(RSI, "AAPL", "neutral", "").action is None


def test_moving_average_crossover_states():
    short_history = _quote_from_closes([100.0] * 10)
    assert moving_average_crossover(short_history, {"ma_short_window": 5, "ma_long_window": 20}) is None

    uptrend = _quote_from_closes([100.0 + i for i in range(60)])
    reading = moving_average_crossover(uptrend, {"ma_short_window": 5, "ma_long_window": 20})
    assert reading is not None
    assert reading.state == "bullish"
    assert reading.action == "BUY"

    downtrend = _quote_from_closes([200.0 - i for i in range(60)])
    reading = moving_average_crossover(downtrend, {"ma_short_window": 5, "ma_long_window": 20})
    assert reading is not None
    assert reading.state == "bearish"
    assert reading.action == "SELL"


def test_rsi_overbought_oversold_states():
    uptrend = _quote_from_closes([100.0 + i for i in range(30)])
    reading = rsi_overbought_oversold(uptrend, {"rsi_window": 14, "rsi_oversold": 30, "rsi_overbought": 70})
    assert reading is not None
    assert reading.state == "overbought"

    downtrend = _quote_from_closes([200.0 - i for i in range(30)])
    reading = rsi_overbought_oversold(downtrend, {"rsi_window": 14, "rsi_oversold": 30, "rsi_overbought": 70})
    assert reading is not None
    assert reading.state == "oversold"


def test_analyst_target_divergence_and_run_all():
    quote_buy = _quote_from_closes([100.0 + i for i in range(60)], target=200.0, rec="buy")
    reading = analyst_target_divergence(quote_buy, {"analyst_threshold_pct": 10.0})
    assert reading is not None
    assert reading.state == "buy"

    quote_sell = _quote_from_closes([100.0] * 60, target=80.0, rec="sell")
    reading = analyst_target_divergence(quote_sell, {"analyst_threshold_pct": 10.0})
    assert reading is not None
    assert reading.state == "sell"

    quote_neutral = _quote_from_closes([100.0] * 60, target=105.0, rec="hold")
    reading = analyst_target_divergence(quote_neutral, {"analyst_threshold_pct": 10.0})
    assert reading is not None
    assert reading.state == "neutral"

    all_readings = run_all_strategies(quote_buy, {})
    assert {r.strategy for r in all_readings} == {MOVING_AVERAGE, RSI, ANALYST}
