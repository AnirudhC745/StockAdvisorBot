"""Pure technical-indicator primitives over daily OHLCV bars.

THE single implementation of the app's indicator math, extracted verbatim
from app/screener/indicators.py and app/data.py (Milestone 3) — those
modules now re-export from here, so every consumer (screener, charts,
backtester, strategies) runs exactly these functions.

Contracts (unchanged from the vetted originals):
  * Aligned output — every function returns Series/tuples indexed like its
    input; the value at row T uses candles up to and including T, never
    after (enforced suite-wide by tests.harness.lookahead).
  * NaN degradation — short history yields NaN warm-up rows; nothing raises
    on thin input.
  * Deterministic — same bars, same numbers, no randomness, no clock.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_YEAR = 252


# --------------------------------------------------------------------------
# Moving averages & oscillators
# --------------------------------------------------------------------------

def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(100)  # zero avg_loss means all gains -> RSI 100


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, sig, line - sig


def cci(bars: pd.DataFrame, window=20) -> pd.Series:
    typical = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    mean = typical.rolling(window).mean()
    mad = (typical - mean).abs().rolling(window).mean()
    return (typical - mean) / (0.015 * mad.replace(0, np.nan))


def williams_r(bars: pd.DataFrame, window=14) -> pd.Series:
    high = bars["High"].rolling(window).max()
    low = bars["Low"].rolling(window).min()
    span = (high - low).replace(0, np.nan)
    return -100 * (high - bars["Close"]) / span


def stochastic(bars: pd.DataFrame, window=14, smooth=3):
    low = bars["Low"].rolling(window).min()
    high = bars["High"].rolling(window).max()
    span = (high - low).replace(0, np.nan)
    k = 100 * (bars["Close"] - low) / span
    d = k.rolling(smooth).mean()
    return k, d


# --------------------------------------------------------------------------
# Volatility & trend strength
# --------------------------------------------------------------------------

def true_range(bars: pd.DataFrame) -> pd.Series:
    prev_close = bars["Close"].shift(1)
    return pd.concat([
        bars["High"] - bars["Low"],
        (bars["High"] - prev_close).abs(),
        (bars["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def atr(bars: pd.DataFrame, window=14) -> pd.Series:
    # Wilder smoothing, the standard ATR definition.
    return true_range(bars).ewm(alpha=1 / window, min_periods=window, adjust=False).mean()


def adx(bars: pd.DataFrame, window=14) -> pd.Series:
    up = bars["High"].diff()
    down = -bars["Low"].diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=bars.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=bars.index)
    atr_w = atr(bars, window)
    plus_di = 100 * plus_dm.ewm(alpha=1 / window, min_periods=window, adjust=False).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1 / window, min_periods=window, adjust=False).mean() / atr_w
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denom
    return dx.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()


# --------------------------------------------------------------------------
# Volume
# --------------------------------------------------------------------------

def obv(bars: pd.DataFrame) -> pd.Series:
    direction = np.sign(bars["Close"].diff()).fillna(0)
    return (direction * bars["Volume"]).cumsum()


def rolling_vwap(bars: pd.DataFrame, window=20) -> pd.Series:
    typical = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    pv = (typical * bars["Volume"]).rolling(window).sum()
    vol = bars["Volume"].rolling(window).sum().replace(0, np.nan)
    return pv / vol


def _close_location_value(bars: pd.DataFrame) -> pd.Series:
    """Chaikin CLV: where the close sits within the bar's range, -1..+1.
    H == L bars contribute 0 (no information, standard convention)."""
    span = (bars["High"] - bars["Low"]).replace(0, np.nan)
    clv = ((bars["Close"] - bars["Low"]) - (bars["High"] - bars["Close"])) / span
    return clv.fillna(0.0)


def accumulation_distribution(bars: pd.DataFrame) -> pd.Series:
    """Chaikin Accumulation/Distribution line: cumulative CLV x volume.
    Unlike OBV (all-or-nothing on the close-to-close sign), A/D weights each
    day by where within its own range it closed — intrabar accumulation."""
    return (_close_location_value(bars) * bars["Volume"]).cumsum()


def chaikin_money_flow(bars: pd.DataFrame, window: int = 20) -> pd.Series:
    """CMF: volume-weighted average CLV over the window, bounded -1..+1."""
    flow = (_close_location_value(bars) * bars["Volume"]).rolling(window).sum()
    vol = bars["Volume"].rolling(window).sum().replace(0, np.nan)
    return flow / vol


# --------------------------------------------------------------------------
# Bands / channels / cloud
# --------------------------------------------------------------------------

def bollinger(close: pd.Series, window=20, num_std=2.0):
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    return mid + num_std * std, mid, mid - num_std * std


def keltner(bars: pd.DataFrame, window=20, mult=2.0):
    mid = ema(bars["Close"], window)
    rng = atr(bars, window) * mult
    return mid + rng, mid, mid - rng


def donchian(bars: pd.DataFrame, window=20):
    return bars["High"].rolling(window).max(), bars["Low"].rolling(window).min()


def ichimoku(bars: pd.DataFrame):
    """Tenkan, Kijun, and the current cloud (senkou A/B computed 26 bars ago,
    i.e. the span values that apply to *today's* bar)."""
    high, low = bars["High"], bars["Low"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    return tenkan, kijun, senkou_a, senkou_b


# --------------------------------------------------------------------------
# Scalar risk stats
# --------------------------------------------------------------------------

def max_drawdown_pct(close: pd.Series) -> float:
    if len(close) < 2:
        return math.nan
    running_max = close.cummax()
    dd = close / running_max - 1.0
    return float(dd.min() * 100.0)


def beta_vs(close: pd.Series, benchmark_close: pd.Series, lookback=TRADING_YEAR) -> float:
    """Regression beta of daily returns vs a benchmark (needs >=60 overlapping
    days). Computed, not fabricated: NaN when there's no usable overlap."""
    if benchmark_close is None:
        return math.nan
    rets = close.pct_change().tail(lookback)
    bench = benchmark_close.pct_change()
    joined = pd.concat([rets, bench], axis=1, join="inner").dropna()
    if len(joined) < 60:
        return math.nan
    var = joined.iloc[:, 1].var()
    if not var or math.isnan(var):
        return math.nan
    return float(joined.iloc[:, 0].cov(joined.iloc[:, 1]) / var)
