"""Vectorized, causal daily signals — the app's live strategies over history.

Indicator math is the SAME code the live app uses (app.data.sma / app.data.rsi)
so a backtest tests exactly what the poller would have done. Everything here
is computed with rolling/EWM windows, which are strictly causal: the value in
row T uses candles up to and including T, never after. Signal semantics mirror
app/strategies.py:

  moving_average : short SMA above long SMA = bullish (buy on the day it
                   crosses up, sell on the day it crosses down — the same
                   state *transitions* the live poller alerts on)
  rsi            : buy while RSI <= oversold, sell while RSI >= overbought
  news           : the replayed news engine's daily BUY/SELL, gated on the
                   configured minimum importance/confidence
  analyst        : no historical archive exists -> never fires in a backtest
                   (surfaced as an explicit skip, per the data report)

Each strategy yields aligned boolean buy/sell Series per symbol; the engine
combines them per the configured ANY / ALL / WEIGHTED rule.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.data import rsi as rsi_series
from app.data import sma
from app.strategies import ANALYST, MOVING_AVERAGE, RSI

from app.backtest.config import (
    COMBINE_ALL,
    COMBINE_WEIGHTED,
    INTEL,
    NEWS,
    BacktestConfig,
)

STRATEGY_SHORT = {MOVING_AVERAGE: "MA", RSI: "RSI", NEWS: "News",
                  ANALYST: "Analyst", INTEL: "Intel"}


@dataclass
class SymbolSignals:
    """Everything the engine needs about one symbol, index-aligned to bars."""
    symbol: str
    bars: pd.DataFrame                 # OHLCV
    ma_short: pd.Series
    ma_long: pd.Series
    rsi: pd.Series
    buy: dict = field(default_factory=dict)    # strategy -> bool Series
    sell: dict = field(default_factory=dict)   # strategy -> bool Series
    news_by_day: dict = field(default_factory=dict)  # date -> verdict dict
    #: intel composite score aligned to the bar calendar (NaN = no fresh
    #: score that day); None when the strategy has no score history.
    intel_score: "pd.Series | None" = None


def build_symbol_signals(
    symbol: str,
    bars: pd.DataFrame,
    cfg: BacktestConfig,
    news_signals: dict | None = None,
    intel_scores: "pd.Series | None" = None,
) -> SymbolSignals:
    """Compute every per-day strategy vote for one symbol, fully vectorized."""
    close = bars["Close"]
    idx = bars.index

    short = sma(close, cfg.ma_short_window)
    long_ = sma(close, cfg.ma_long_window)
    r = rsi_series(close, cfg.rsi_window)

    # MA crossover: state transitions, exactly like the live poller's
    # edge-triggering. NaN warmup rows can never fire.
    above = (short > long_) & short.notna() & long_.notna()
    cross_up = above & ~above.shift(1, fill_value=False)
    cross_down = ~above & above.shift(1, fill_value=False) & short.notna() & long_.notna()

    rsi_valid = r.notna() & (np.arange(len(r)) >= cfg.rsi_window)
    rsi_buy = rsi_valid & (r <= cfg.rsi_oversold)
    rsi_sell = rsi_valid & (r >= cfg.rsi_overbought)

    news_buy = pd.Series(False, index=idx)
    news_sell = pd.Series(False, index=idx)
    news_by_day = {}
    if news_signals:
        # Snap each verdict onto the first trading day >= its effective date,
        # then gate on the configured thresholds.
        positions = idx.searchsorted([pd.Timestamp(d) for d in news_signals])
        for (day, verdict), pos in zip(news_signals.items(), positions):
            if pos >= len(idx):
                continue
            ts = idx[pos]
            news_by_day[ts] = verdict
            strong = (
                verdict["importance"] >= cfg.news_min_importance
                and verdict["confidence"] >= cfg.news_min_confidence
            )
            if strong and verdict["signal"] == "BUY":
                news_buy.loc[ts] = True
            elif strong and verdict["signal"] == "SELL":
                news_sell.loc[ts] = True

    never = pd.Series(False, index=idx)

    # Intel score threshold (M15): scores land on their sweep dates and
    # stay in force for up to `intel_max_stale_days` sessions. Entries and
    # exits are edge-triggered TRANSITIONS through the hysteresis bounds —
    # the same semantics as the live SignalPolicy and the MA crossover.
    intel_buy, intel_sell = never, never
    aligned = None
    if intel_scores is not None and len(intel_scores):
        clean = intel_scores.dropna().sort_index()
        clean = clean[~clean.index.duplicated(keep="last")]
        aligned = clean.reindex(idx, method="ffill",
                                limit=max(0, cfg.intel_max_stale_days))
        entered = aligned.notna() & (aligned >= cfg.intel_enter_score)
        exited = aligned.notna() & (aligned <= cfg.intel_exit_score)
        intel_buy = entered & ~entered.shift(1, fill_value=False)
        intel_sell = exited & ~exited.shift(1, fill_value=False)

    return SymbolSignals(
        symbol=symbol,
        bars=bars,
        ma_short=short,
        ma_long=long_,
        rsi=r,
        buy={
            MOVING_AVERAGE: cross_up,
            RSI: rsi_buy,
            NEWS: news_buy,
            ANALYST: never,  # no historical targets -> strategy skipped
            INTEL: intel_buy,
        },
        sell={
            MOVING_AVERAGE: cross_down,
            RSI: rsi_sell,
            NEWS: news_sell,
            ANALYST: never,
            INTEL: intel_sell,
        },
        news_by_day=news_by_day,
        intel_score=aligned,
    )


def combine_votes(
    sig: SymbolSignals,
    strategies: list,
    mode: str,
    weights: dict,
    min_score: float,
    side: str,
) -> pd.Series:
    """Fold per-strategy votes into one boolean 'trade today' Series."""
    table = sig.buy if side == "buy" else sig.sell
    votes = [table[s] for s in strategies if s in table]
    if not votes:
        return pd.Series(False, index=sig.bars.index)
    stacked = pd.concat(votes, axis=1)
    if mode == COMBINE_ALL:
        return stacked.all(axis=1)
    if mode == COMBINE_WEIGHTED:
        w = np.array([weights.get(s, 1.0) for s in strategies if s in table])
        return (stacked.to_numpy(dtype=float) @ w) >= min_score
    return stacked.any(axis=1)  # COMBINE_ANY


def firing_reasons(sig: SymbolSignals, strategies: list, ts, side: str,
                   cfg: BacktestConfig) -> list[str]:
    """Human-readable attribution for a signal day (Signal Attribution)."""
    table = sig.buy if side == "buy" else sig.sell
    reasons = []
    for s in strategies:
        series = table.get(s)
        if series is None or ts not in series.index or not bool(series.loc[ts]):
            continue
        if s == MOVING_AVERAGE:
            reasons.append(
                f"MA {cfg.ma_short_window}/{cfg.ma_long_window} crossed "
                f"{'up' if side == 'buy' else 'down'}"
            )
        elif s == RSI:
            val = sig.rsi.loc[ts]
            bound = cfg.rsi_oversold if side == "buy" else cfg.rsi_overbought
            cmp_ = "≤" if side == "buy" else "≥"
            reasons.append(f"RSI({cfg.rsi_window}) {val:.1f} {cmp_} {bound:.0f}")
        elif s == NEWS:
            verdict = sig.news_by_day.get(ts, {})
            reasons.append(
                f"News {verdict.get('signal', '')} · {verdict.get('event_type', '')} "
                f"(imp {verdict.get('importance', 0)})"
            )
        elif s == INTEL:
            score = (float(sig.intel_score.loc[ts])
                     if sig.intel_score is not None
                     and ts in sig.intel_score.index else float("nan"))
            if side == "buy":
                reasons.append(f"Intel score {score:.1f} crossed "
                               f"≥ {cfg.intel_enter_score:.0f}")
            else:
                reasons.append(f"Intel score {score:.1f} fell "
                               f"≤ {cfg.intel_exit_score:.0f}")
    return reasons
