"""Technical pillar engine — the screener's vetted metric set behind the
FeatureEngine contract.

`snapshot()` here IS app/screener/indicators.snapshot, moved verbatim
(Milestone 3); the legacy module re-exports it, and golden fixtures pinned
before the move prove the outputs are bit-identical. TechnicalEngine wraps
it per-symbol with:

  * memoization keyed by (bars fingerprint, benchmark fingerprint) — a warm
    re-sweep recomputes nothing (D7 tier a);
  * an in-process ProcessPool for large universes — one snapshot costs
    ~9 ms, so 5k symbols single-threaded would blow the sweep budget; the
    pool brings it to a few seconds. M8's orchestration may later own the
    pool; the engine works either way (workers=1 forces serial).

Feature frame vs legacy dict: the engine emits float32 numerics only —
booleans as 0/1, `ichimoku_cloud` re-encoded as ichimoku_cloud_pos
(above=+1, inside=0, below=-1), and the string `signal` column dropped
(it's a 1:1 threshold rendering of `score`; delivery layers derive it).
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from app.intel.core.errors import FailureRecord
from app.intel.core.types import Capability, Pillar
from app.intel.data.cache import bars_fingerprint
from app.intel.features import ta
from app.intel.features.base import (
    FeatureEngine,
    FeatureFrame,
    FeatureSpec,
    SweepContext,
)
from app.intel.features.registry import register_engine
from app.intel.features.ta import TRADING_YEAR

# Column groups reused by the scanner and the filter registry.
BOOL_COLUMNS = [
    "above_ema20", "above_ema50", "above_ema200", "above_sma50", "above_sma200",
    "above_vwap20", "ma50_above_ma200", "golden_cross", "death_cross",
    "new_high_52w", "new_low_52w", "breakout_20d", "breakdown_20d",
]

_CLOUD_POS = {"above": 1.0, "inside": 0.0, "below": -1.0}


def _last(series) -> float:
    """Final value of a Series as a plain float (NaN when empty/NaN)."""
    if series is None or len(series) == 0:
        return math.nan
    value = series.iloc[-1]
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _pct(numer: float, denom: float) -> float:
    if not (math.isfinite(numer) and math.isfinite(denom)) or denom == 0:
        return math.nan
    return (numer / denom - 1.0) * 100.0


def _return_pct(close: pd.Series, bars_back: int) -> float:
    if len(close) <= bars_back:
        return math.nan
    return _pct(float(close.iloc[-1]), float(close.iloc[-1 - bars_back]))


def _crossed(fast: pd.Series, slow: pd.Series, within=20, direction="up") -> bool:
    """Did `fast` cross `slow` within the last `within` bars?"""
    diff = (fast - slow).tail(within + 1).dropna()
    if len(diff) < 2:
        return False
    signs = np.sign(diff.to_numpy())
    if direction == "up":
        return bool(((signs[:-1] <= 0) & (signs[1:] > 0)).any())
    return bool(((signs[:-1] >= 0) & (signs[1:] < 0)).any())


def technical_score(m: dict) -> float:
    """Deterministic 0-100 composite of trend / momentum / volume conditions.
    Purely a convenience ranking -- every input is visible in the table."""
    points, total = 0.0, 0.0

    def add(weight: float, condition) -> None:
        nonlocal points, total
        if condition is None:
            return  # metric unavailable -> excluded from the denominator
        total += weight
        if condition:
            points += weight

    def cond(value: float, low: float, high: float | None = None):
        if not math.isfinite(value):
            return None
        return value >= low and (high is None or value <= high)

    # Trend (45)
    add(9, m["above_ema20"] if math.isfinite(m["ema20"]) else None)
    add(9, m["above_ema50"] if math.isfinite(m["ema50"]) else None)
    add(9, m["above_sma200"] if math.isfinite(m["sma200"]) else None)
    add(9, m["ma50_above_ma200"] if math.isfinite(m["sma200"]) else None)
    add(9, cond(m["sma50_slope_pct"], 0.0))
    # Momentum (40)
    add(10, cond(m["rsi14"], 50.0, 70.0))
    add(10, cond(m["macd_hist"], 0.0))
    add(10, cond(m["ret_1m_pct"], 0.0))
    add(10, cond(m["ret_3m_pct"], 0.0))
    # Participation (15)
    add(8, cond(m["rel_volume"], 1.0))
    add(7, cond(m["from_high_52w_pct"], -10.0))

    if total == 0:
        return math.nan
    return round(points / total * 100.0)


def snapshot(bars: pd.DataFrame, benchmark_close: pd.Series | None = None) -> dict:
    """Compute the full screener metric set for the latest bar of `bars`.

    `bars`: daily OHLCV DataFrame (DatetimeIndex, columns Open/High/Low/Close/
    Volume), ideally ~2 years. Short histories yield NaN where undefined.
    """
    bars = bars.dropna(subset=["Close"])
    close, high, low, volume = bars["Close"], bars["High"], bars["Low"], bars["Volume"]
    m: dict = {}

    price = _last(close)
    prev_close = _last(close.iloc[:-1]) if len(close) > 1 else math.nan
    today_open = _last(bars["Open"])
    m["price"] = price
    m["prev_close"] = prev_close
    m["change_pct"] = _pct(price, prev_close)
    m["gap_pct"] = _pct(today_open, prev_close)

    # Volume / liquidity
    m["volume"] = _last(volume)
    m["avg_volume"] = _last(volume.rolling(63).mean())
    if not math.isfinite(m["avg_volume"]):
        m["avg_volume"] = _last(volume.expanding().mean())
    m["rel_volume"] = (m["volume"] / m["avg_volume"]
                       if math.isfinite(m["volume"]) and m["avg_volume"] else math.nan)
    m["dollar_volume"] = (price * m["volume"]
                          if math.isfinite(price) and math.isfinite(m["volume"]) else math.nan)

    # Volatility / risk
    atr14 = _last(ta.atr(bars, 14))
    m["atr"] = atr14
    m["atr_pct"] = atr14 / price * 100.0 if math.isfinite(atr14) and price else math.nan
    day_range_pct = ((high - low) / close.replace(0, np.nan) * 100.0)
    m["adr_pct"] = _last(day_range_pct.rolling(20).mean())
    daily_ret = close.pct_change()
    m["volatility_30d_pct"] = _last(daily_ret.rolling(30).std() * math.sqrt(TRADING_YEAR) * 100)
    m["volatility_90d_pct"] = _last(daily_ret.rolling(90).std() * math.sqrt(TRADING_YEAR) * 100)
    m["beta"] = ta.beta_vs(close, benchmark_close)
    m["max_drawdown_pct"] = ta.max_drawdown_pct(close.tail(TRADING_YEAR))

    # Oscillators
    m["rsi14"] = _last(ta.rsi(close, 14)) if len(close) > 14 else math.nan
    macd_line, macd_sig, macd_hist = ta.macd(close)
    m["macd"] = _last(macd_line)
    m["macd_signal"] = _last(macd_sig)
    m["macd_hist"] = _last(macd_hist)
    m["adx14"] = _last(ta.adx(bars, 14))
    m["cci20"] = _last(ta.cci(bars, 20))
    m["willr14"] = _last(ta.williams_r(bars, 14))
    stoch_k, stoch_d = ta.stochastic(bars)
    m["stoch_k"] = _last(stoch_k)
    m["stoch_d"] = _last(stoch_d)
    m["momentum_10d_pct"] = _return_pct(close, 10)
    m["roc_20d_pct"] = _return_pct(close, 20)
    obv_series = ta.obv(bars)
    m["obv"] = _last(obv_series)
    obv_prior = obv_series.iloc[-21] if len(obv_series) > 21 else math.nan
    vol_20d = volume.tail(20).sum()
    m["obv_trend_20d"] = (float((obv_series.iloc[-1] - obv_prior) / vol_20d * 100.0)
                          if len(obv_series) > 21 and vol_20d else math.nan)

    # Moving averages + distances
    for span in (9, 20, 50, 100, 200):
        m[f"ema{span}"] = _last(ta.ema(close, span))
    for window in (20, 50, 100, 200):
        m[f"sma{window}"] = _last(ta.sma(close, window))
    for key in ("ema20", "ema50", "ema200", "sma50", "sma200"):
        m[f"price_vs_{key}_pct"] = _pct(price, m[key])
        m[f"above_{key}"] = bool(math.isfinite(m[key]) and price > m[key])
    m["above_ema20"] = bool(math.isfinite(m["ema20"]) and price > m["ema20"])

    vwap20 = _last(ta.rolling_vwap(bars, 20))
    m["vwap20"] = vwap20
    m["price_vs_vwap20_pct"] = _pct(price, vwap20)
    m["above_vwap20"] = bool(math.isfinite(vwap20) and price > vwap20)

    sma50_full = ta.sma(close, 50)
    sma200_full = ta.sma(close, 200)
    m["ma50_above_ma200"] = bool(
        math.isfinite(m["sma50"]) and math.isfinite(m["sma200"]) and m["sma50"] > m["sma200"])
    m["golden_cross"] = _crossed(sma50_full, sma200_full, within=20, direction="up")
    m["death_cross"] = _crossed(sma50_full, sma200_full, within=20, direction="down")
    sma50_past = sma50_full.iloc[-21] if len(sma50_full) > 21 else math.nan
    m["sma50_slope_pct"] = _pct(m["sma50"], float(sma50_past)) if math.isfinite(m["sma50"]) else math.nan

    # Bands / channels
    bb_up, bb_mid, bb_low = ta.bollinger(close)
    bb_up_v, bb_mid_v, bb_low_v = _last(bb_up), _last(bb_mid), _last(bb_low)
    m["bb_upper"], m["bb_lower"] = bb_up_v, bb_low_v
    width = bb_up_v - bb_low_v
    m["bb_pos_pct"] = ((price - bb_low_v) / width * 100.0
                       if math.isfinite(width) and width > 0 else math.nan)
    m["bb_width_pct"] = (width / bb_mid_v * 100.0
                         if math.isfinite(width) and bb_mid_v else math.nan)
    kc_up, _kc_mid, kc_low = ta.keltner(bars)
    kc_up_v, kc_low_v = _last(kc_up), _last(kc_low)
    kc_width = kc_up_v - kc_low_v
    m["keltner_pos_pct"] = ((price - kc_low_v) / kc_width * 100.0
                            if math.isfinite(kc_width) and kc_width > 0 else math.nan)
    don_hi, don_lo = ta.donchian(bars, 20)
    don_hi_v, don_lo_v = _last(don_hi), _last(don_lo)
    don_width = don_hi_v - don_lo_v
    m["donchian_pos_pct"] = ((price - don_lo_v) / don_width * 100.0
                             if math.isfinite(don_width) and don_width > 0 else math.nan)
    # Breakout = closing beyond yesterday's 20-day channel edge.
    prior_hi = _last(don_hi.iloc[:-1]) if len(don_hi) > 1 else math.nan
    prior_lo = _last(don_lo.iloc[:-1]) if len(don_lo) > 1 else math.nan
    m["breakout_20d"] = bool(math.isfinite(prior_hi) and price > prior_hi)
    m["breakdown_20d"] = bool(math.isfinite(prior_lo) and price < prior_lo)

    tenkan, kijun, senkou_a, senkou_b = ta.ichimoku(bars)
    m["ichimoku_tenkan"] = _last(tenkan)
    m["ichimoku_kijun"] = _last(kijun)
    cloud_a, cloud_b = _last(senkou_a), _last(senkou_b)
    if math.isfinite(cloud_a) and math.isfinite(cloud_b) and math.isfinite(price):
        top, bottom = max(cloud_a, cloud_b), min(cloud_a, cloud_b)
        m["ichimoku_cloud"] = "above" if price > top else ("below" if price < bottom else "inside")
    else:
        m["ichimoku_cloud"] = None

    # 52-week structure
    year = bars.tail(TRADING_YEAR)
    high52 = float(year["High"].max()) if len(year) else math.nan
    low52 = float(year["Low"].min()) if len(year) else math.nan
    m["high_52w"], m["low_52w"] = high52, low52
    m["from_high_52w_pct"] = _pct(price, high52)
    m["from_low_52w_pct"] = _pct(price, low52)
    today_high = _last(high)
    today_low = _last(low)
    m["new_high_52w"] = bool(math.isfinite(today_high) and len(year) > 5 and today_high >= high52)
    m["new_low_52w"] = bool(math.isfinite(today_low) and len(year) > 5 and today_low <= low52)

    # Returns
    m["ret_1w_pct"] = _return_pct(close, 5)
    m["ret_1m_pct"] = _return_pct(close, 21)
    m["ret_3m_pct"] = _return_pct(close, 63)
    m["ret_6m_pct"] = _return_pct(close, 126)
    m["ret_1y_pct"] = _return_pct(close, TRADING_YEAR)
    last_ts = bars.index[-1]
    ytd = close[close.index.year == last_ts.year]
    m["ret_ytd_pct"] = _pct(price, float(ytd.iloc[0])) if len(ytd) > 1 else math.nan

    # Relative strength vs benchmark (3-month excess return)
    if benchmark_close is not None and len(benchmark_close) > 63:
        bench_ret = _return_pct(benchmark_close.dropna(), 63)
        m["rel_strength_3m_pct"] = (m["ret_3m_pct"] - bench_ret
                                    if math.isfinite(m["ret_3m_pct"]) and math.isfinite(bench_ret)
                                    else math.nan)
    else:
        m["rel_strength_3m_pct"] = math.nan

    m["score"] = technical_score(m)
    if math.isfinite(m["score"]):
        m["signal"] = "BUY" if m["score"] >= 70 else ("SELL" if m["score"] <= 30 else "HOLD")
    else:
        m["signal"] = None
    return m


# --------------------------------------------------------------------------
# Feature specs — one identity card per emitted column
# --------------------------------------------------------------------------

def _S(key: str, description: str, lookback: int,
       hib: bool | None = None) -> FeatureSpec:
    return FeatureSpec(key=key, pillar=Pillar.TECHNICAL, description=description,
                       lookback_bars=lookback, requires=Capability.DAILY_BARS,
                       higher_is_better=hib)


SPECS: tuple[FeatureSpec, ...] = (
    _S("price", "Last close", 1),
    _S("prev_close", "Prior session close", 2),
    _S("change_pct", "1-day close-to-close return %", 2),
    _S("gap_pct", "Today's open vs prior close %", 2),
    _S("volume", "Last session share volume", 1),
    _S("avg_volume", "63-day average volume (expanding fallback)", 63),
    _S("rel_volume", "Today's volume / 63-day average", 63, True),
    _S("dollar_volume", "Price x volume (liquidity)", 1, True),
    _S("atr", "ATR(14), Wilder", 15),
    _S("atr_pct", "ATR(14) as % of price", 15, False),
    _S("adr_pct", "20-day average daily range %", 20),
    _S("volatility_30d_pct", "30-day annualized realized vol %", 31, False),
    _S("volatility_90d_pct", "90-day annualized realized vol %", 91, False),
    _S("beta", "Regression beta vs benchmark, 1y daily", TRADING_YEAR + 1),
    _S("max_drawdown_pct", "Worst peak-to-trough % over 1y (negative)", TRADING_YEAR, True),
    _S("rsi14", "RSI(14)", 15),
    _S("macd", "MACD line (12,26)", 35),
    _S("macd_signal", "MACD signal (9)", 35),
    _S("macd_hist", "MACD histogram", 35, True),
    _S("adx14", "ADX(14) trend strength", 28),
    _S("cci20", "Commodity Channel Index (20)", 20),
    _S("willr14", "Williams %R (14)", 14),
    _S("stoch_k", "Stochastic %K (14)", 17),
    _S("stoch_d", "Stochastic %D (3)", 17),
    _S("momentum_10d_pct", "10-day price change %", 11, True),
    _S("roc_20d_pct", "20-day rate of change %", 21, True),
    _S("obv", "On-balance volume (cumulative)", 2),
    _S("obv_trend_20d", "OBV 20-day change scaled by 20-day volume, %", 21, True),
    _S("ema9", "EMA(9)", 9), _S("ema20", "EMA(20)", 20), _S("ema50", "EMA(50)", 50),
    _S("ema100", "EMA(100)", 100), _S("ema200", "EMA(200)", 200),
    _S("sma20", "SMA(20)", 20), _S("sma50", "SMA(50)", 50),
    _S("sma100", "SMA(100)", 100), _S("sma200", "SMA(200)", 200),
    _S("price_vs_ema20_pct", "Price distance from EMA20 %", 20, True),
    _S("above_ema20", "Close above EMA20 (0/1)", 20, True),
    _S("price_vs_ema50_pct", "Price distance from EMA50 %", 50, True),
    _S("above_ema50", "Close above EMA50 (0/1)", 50, True),
    _S("price_vs_ema200_pct", "Price distance from EMA200 %", 200, True),
    _S("above_ema200", "Close above EMA200 (0/1)", 200, True),
    _S("price_vs_sma50_pct", "Price distance from SMA50 %", 50, True),
    _S("above_sma50", "Close above SMA50 (0/1)", 50, True),
    _S("price_vs_sma200_pct", "Price distance from SMA200 %", 200, True),
    _S("above_sma200", "Close above SMA200 (0/1)", 200, True),
    _S("vwap20", "20-day rolling VWAP", 20),
    _S("price_vs_vwap20_pct", "Price distance from VWAP20 %", 20, True),
    _S("above_vwap20", "Close above VWAP20 (0/1)", 20, True),
    _S("ma50_above_ma200", "SMA50 above SMA200 (0/1)", 200, True),
    _S("golden_cross", "SMA50 crossed above SMA200 within 20 bars (0/1)", 221, True),
    _S("death_cross", "SMA50 crossed below SMA200 within 20 bars (0/1)", 221, False),
    _S("sma50_slope_pct", "SMA50 change over 21 bars %", 71, True),
    _S("bb_upper", "Bollinger upper band (20, 2sd)", 20),
    _S("bb_lower", "Bollinger lower band (20, 2sd)", 20),
    _S("bb_pos_pct", "Position within Bollinger band, 0-100%", 20),
    _S("bb_width_pct", "Bollinger band width as % of mid", 20),
    _S("keltner_pos_pct", "Position within Keltner channel, %", 20),
    _S("donchian_pos_pct", "Position within 20-day Donchian channel, %", 20),
    _S("breakout_20d", "Close above yesterday's 20-day high (0/1)", 21, True),
    _S("breakdown_20d", "Close below yesterday's 20-day low (0/1)", 21, False),
    _S("ichimoku_tenkan", "Ichimoku conversion line (9)", 9),
    _S("ichimoku_kijun", "Ichimoku base line (26)", 26),
    _S("ichimoku_cloud_pos", "Price vs cloud: above=+1, inside=0, below=-1", 78, True),
    _S("high_52w", "52-week high", TRADING_YEAR),
    _S("low_52w", "52-week low", TRADING_YEAR),
    _S("from_high_52w_pct", "Distance from 52-week high % (negative below)", TRADING_YEAR, True),
    _S("from_low_52w_pct", "Distance above 52-week low %", TRADING_YEAR),
    _S("new_high_52w", "Made a fresh 52-week high today (0/1)", TRADING_YEAR, True),
    _S("new_low_52w", "Made a fresh 52-week low today (0/1)", TRADING_YEAR, False),
    _S("ret_1w_pct", "5-bar return %", 6, True),
    _S("ret_1m_pct", "21-bar return %", 22, True),
    _S("ret_3m_pct", "63-bar return %", 64, True),
    _S("ret_6m_pct", "126-bar return %", 127, True),
    _S("ret_1y_pct", "252-bar return %", TRADING_YEAR + 1, True),
    _S("ret_ytd_pct", "Return since first bar of the calendar year %", TRADING_YEAR, True),
    _S("rel_strength_3m_pct", "3-month excess return vs benchmark, pct pts", 64, True),
    _S("score", "Legacy 0-100 trend/momentum/participation composite "
       "(superseded by the scoring layer in M8, kept for continuity)", 253, True),
)

_SPEC_KEYS = [spec.key for spec in SPECS]


def _numeric_row(m: dict) -> dict[str, float]:
    """Legacy snapshot dict -> pure-float feature row (specs order)."""
    row: dict[str, float] = {}
    for key in _SPEC_KEYS:
        if key == "ichimoku_cloud_pos":
            row[key] = _CLOUD_POS.get(m.get("ichimoku_cloud"), math.nan)
            continue
        value = m.get(key)
        if value is None:
            row[key] = math.nan
        elif isinstance(value, bool):
            row[key] = 1.0 if value else 0.0
        else:
            row[key] = float(value)
    return row


def _compute_chunk(items: list[tuple[str, pd.DataFrame]],
                   benchmark_close: pd.Series | None):
    """Picklable worker: [(symbol, bars)] -> (rows, [(symbol, error)])."""
    rows: dict[str, dict[str, float]] = {}
    errors: list[tuple[str, str]] = []
    for symbol, bars in items:
        try:
            rows[symbol] = _numeric_row(snapshot(bars, benchmark_close))
        except Exception as exc:  # noqa: BLE001 — one bad symbol can't kill a chunk
            errors.append((symbol, f"{type(exc).__name__}: {exc}"))
    return rows, errors


@register_engine
class TechnicalEngine(FeatureEngine):
    key = "technical"
    pillar = Pillar.TECHNICAL
    cpu_bound = True

    #: below this many uncached symbols, process-pool overhead beats the win
    PARALLEL_THRESHOLD = 256
    CHUNK = 64

    def __init__(self, max_workers: int = 0, memo_size: int = 16384):
        self._max_workers = max_workers          # 0 = auto (cores - 2)
        self._memo: OrderedDict[tuple, dict[str, float]] = OrderedDict()
        self._memo_size = memo_size
        self.memo_hits = 0
        self.memo_misses = 0

    def specs(self) -> tuple[FeatureSpec, ...]:
        return SPECS

    def requires(self) -> Capability:
        return Capability.DAILY_BARS

    # ---- compute -------------------------------------------------------------

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        if not bars:
            return self.empty_frame(ctx)

        bench = ctx.benchmark_close
        bench_fp = bars_fingerprint(bench)

        rows: dict[str, dict[str, float]] = {}
        todo: list[tuple[str, pd.DataFrame, tuple]] = []
        for symbol, frame in bars.items():
            memo_key = (bars_fingerprint(frame), bench_fp)
            cached = self._memo.get(memo_key)
            if cached is not None:
                self._memo.move_to_end(memo_key)
                self.memo_hits += 1
                rows[symbol] = cached
            else:
                self.memo_misses += 1
                todo.append((symbol, frame, memo_key))

        errors: list[tuple[str, str]] = []
        if todo:
            fresh, errors = self._compute_todo(todo, bench)
            keys_by_symbol = {symbol: memo_key for symbol, _f, memo_key in todo}
            for symbol, row in fresh.items():
                rows[symbol] = row
                self._memo[keys_by_symbol[symbol]] = row
                self._memo.move_to_end(keys_by_symbol[symbol])
            while len(self._memo) > self._memo_size:
                self._memo.popitem(last=False)

        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(index=[s for s in bars if s in rows], columns=_SPEC_KEYS)
        df = df.astype("float32")
        df.index.name = "symbol"

        as_of_str = str(ctx.as_of)
        failures = tuple(
            FailureRecord(symbol=symbol, engine=self.key, kind="compute_error",
                          detail=detail, as_of=as_of_str)
            for symbol, detail in errors)
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key,
                            failures=failures)

    def _compute_todo(self, todo, bench):
        items = [(symbol, frame) for symbol, frame, _k in todo]
        if len(items) < self.PARALLEL_THRESHOLD or self._workers() == 1:
            return _compute_chunk(items, bench)
        chunks = [items[i:i + self.CHUNK] for i in range(0, len(items), self.CHUNK)]
        rows: dict[str, dict[str, float]] = {}
        errors: list[tuple[str, str]] = []
        try:
            with ProcessPoolExecutor(max_workers=self._workers()) as pool:
                for chunk_rows, chunk_errors in pool.map(
                        _compute_chunk, chunks, [bench] * len(chunks)):
                    rows.update(chunk_rows)
                    errors.extend(chunk_errors)
        except Exception:  # noqa: BLE001 — pool failure (sandbox, spawn) -> serial fallback
            return _compute_chunk(items, bench)
        return rows, errors

    def _workers(self) -> int:
        if self._max_workers > 0:
            return self._max_workers
        return max(1, (os.cpu_count() or 4) - 2)

    @property
    def cache_info(self) -> dict:
        return {"hits": self.memo_hits, "misses": self.memo_misses,
                "size": len(self._memo)}
