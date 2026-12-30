import math

import numpy as np
import pandas as pd
import pytest

from app.screener.indicators import (
    atr,
    bollinger,
    donchian,
    ema,
    macd,
    max_drawdown_pct,
    obv,
    snapshot,
    technical_score,
)


def _sample_bars(n: int = 260, start: float = 100.0, step: float = 0.5) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-01", periods=n)
    close = np.array([start + i * step for i in range(n)], dtype=float)
    return pd.DataFrame(
        {
            "Open": close - 0.25,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(n, 1_000_000.0),
        },
        index=dates,
    )


def test_series_indicators_produce_expected_shapes_and_values():
    bars = _sample_bars(60)
    close = bars["Close"]

    ema_out = ema(close, 10)
    assert len(ema_out) == 60
    assert math.isnan(ema_out.iloc[8])
    assert math.isfinite(ema_out.iloc[-1])

    line, sig, hist = macd(close)
    assert len(line) == len(sig) == len(hist) == 60
    assert hist.iloc[-1] == pytest.approx(line.iloc[-1] - sig.iloc[-1])

    upper, mid, lower = bollinger(close, window=20)
    assert upper.iloc[-1] > mid.iloc[-1] > lower.iloc[-1]

    d_high, d_low = donchian(bars, window=20)
    assert d_high.iloc[-1] == pytest.approx(bars["High"].tail(20).max())
    assert d_low.iloc[-1] == pytest.approx(bars["Low"].tail(20).min())

    atr_vals = atr(bars, window=14)
    assert atr_vals.iloc[-1] > 0

    obv_vals = obv(bars)
    assert obv_vals.iloc[-1] == pytest.approx(59 * 1_000_000.0)


def test_max_drawdown_pct():
    s = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert max_drawdown_pct(s) == pytest.approx(-25.0)
    assert math.isnan(max_drawdown_pct(pd.Series([100.0])))


def test_snapshot_short_and_full_history():
    short = _sample_bars(10)
    snap_short = snapshot(short)
    assert snap_short["price"] == pytest.approx(short["Close"].iloc[-1])
    assert math.isnan(snap_short["sma200"])

    full = _sample_bars(260)
    snap_full = snapshot(full, benchmark_close=full["Close"])
    assert snap_full["above_sma200"] is True
    assert snap_full["above_ema20"] is True
    assert snap_full["beta"] == pytest.approx(1.0, rel=1e-4)
    score = technical_score(snap_full)
    assert 0 <= score <= 100
