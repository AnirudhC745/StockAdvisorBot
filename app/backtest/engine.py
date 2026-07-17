"""Event-driven portfolio simulator.

The daily loop enforces the no-look-ahead contract structurally:

  1. At today's OPEN: fill orders queued yesterday (they were decided using
     only yesterday's data; the open is the first price after that decision).
  2. At today's CLOSE: mark positions to market, then evaluate exit and entry
     signals using indicator/news values THROUGH today. Resulting orders
     either fill at today's close (if configured) or queue for tomorrow's
     open. Nothing inspects a bar after today — the loop hasn't reached it.

Risk exits (stop loss / take profit / trailing stop / max hold) are evaluated
on closing prices, not intraday highs/lows, so results never depend on
assumptions about intrabar path. Fills apply slippage against the trader and
a flat per-side commission. Everything is deterministic.
"""

import logging
from dataclasses import dataclass, field

import pandas as pd

from app.backtest.config import EXEC_CLOSE, BacktestConfig
from app.backtest.signals import SymbolSignals, combine_votes, firing_reasons

log = logging.getLogger(__name__)


@dataclass
class Trade:
    symbol: str
    entry_date: object
    entry_price: float
    shares: float
    buy_reasons: list
    exit_date: object = None
    exit_price: float = 0.0
    sell_reasons: list = field(default_factory=list)
    pnl: float = 0.0
    return_pct: float = 0.0
    holding_days: int = 0
    news_headline: str = ""
    entry_rsi: float = float("nan")
    entry_ma_short: float = float("nan")
    entry_ma_long: float = float("nan")
    equity_after: float = 0.0

    def to_row(self) -> dict:
        return {
            "symbol": self.symbol,
            "entry_date": str(getattr(self.entry_date, "date", lambda: self.entry_date)()),
            "entry_price": round(self.entry_price, 4),
            "exit_date": str(getattr(self.exit_date, "date", lambda: self.exit_date)()),
            "exit_price": round(self.exit_price, 4),
            "shares": round(self.shares, 6),
            "return_pct": round(self.return_pct, 3),
            "pnl": round(self.pnl, 2),
            "holding_days": self.holding_days,
            "buy_reasons": "; ".join(self.buy_reasons),
            "sell_reasons": "; ".join(self.sell_reasons),
            "news": self.news_headline,
            "entry_rsi": None if pd.isna(self.entry_rsi) else round(self.entry_rsi, 1),
            "entry_ma_short": None if pd.isna(self.entry_ma_short) else round(self.entry_ma_short, 2),
            "entry_ma_long": None if pd.isna(self.entry_ma_long) else round(self.entry_ma_long, 2),
            "equity_after": round(self.equity_after, 2),
        }


@dataclass
class _Position:
    shares: float
    entry_price: float
    entry_date: object
    entry_index: int          # position in the master calendar
    reasons: list
    peak_close: float
    news_headline: str = ""
    entry_rsi: float = float("nan")
    entry_ma_short: float = float("nan")
    entry_ma_long: float = float("nan")


@dataclass
class BacktestResult:
    config: BacktestConfig
    trades: list
    daily: pd.DataFrame            # equity, cash, exposure, n_positions, benchmark
    metrics: dict
    replay: list                   # one frame per trading day (Indicator Replay)
    per_symbol: dict               # symbol -> {trades, win_rate, pnl, avg_return}
    warnings: list = field(default_factory=list)


class CancelledError(Exception):
    pass


def run_backtest(
    cfg: BacktestConfig,
    signals: dict,                 # symbol -> SymbolSignals
    benchmark_bars: "pd.DataFrame | None" = None,
    progress=None,                 # callable(done, total)
    should_stop=None,              # callable() -> bool
    record_replay: bool = True,    # grid runs skip replay frames for speed
    date_start=None,               # trade only within [date_start, date_end];
    date_end=None,                 # indicators still warm up on earlier bars
) -> BacktestResult:
    from app.backtest.metrics import compute_metrics

    symbols = [s for s in cfg.symbols if s in signals]
    if not symbols:
        raise ValueError("No symbols with price history to backtest.")

    calendar = sorted(set().union(*(signals[s].bars.index for s in symbols)))
    if date_start is not None:
        calendar = [ts for ts in calendar if ts >= pd.Timestamp(date_start)]
    if date_end is not None:
        calendar = [ts for ts in calendar if ts <= pd.Timestamp(date_end)]
    n_days = len(calendar)
    if n_days < 2:
        raise ValueError("Not enough history in the selected range.")

    # Precompute the combined per-day buy/sell decisions (vectorized).
    buy_votes = {
        s: combine_votes(signals[s], cfg.buy_strategies, cfg.combine_mode,
                         cfg.weights, cfg.min_score, "buy")
        for s in symbols
    }
    sell_votes = {
        s: combine_votes(signals[s], cfg.sell_strategies, cfg.sell_combine_mode,
                         cfg.weights, cfg.min_score, "sell")
        for s in symbols
    }

    from app.backtest.costs import make_slippage_fn
    slip_fn = make_slippage_fn(cfg, signals)   # "fixed" -> the legacy constant
    cash = cfg.starting_capital
    positions: dict[str, _Position] = {}
    pending: list[dict] = []       # orders decided earlier, filling at next open
    last_exit_index: dict[str, int] = {}
    trades: list[Trade] = []
    daily_rows = []
    replay = []

    def close_position(symbol: str, price: float, ts, i: int, reasons: list):
        nonlocal cash
        pos = positions.pop(symbol)
        fill = price * (1 - slip_fn(symbol, ts))
        proceeds = pos.shares * fill - cfg.commission
        cash += proceeds
        cost = pos.shares * pos.entry_price
        trade = Trade(
            symbol=symbol, entry_date=pos.entry_date, entry_price=pos.entry_price,
            shares=pos.shares, buy_reasons=pos.reasons, exit_date=ts,
            exit_price=fill, sell_reasons=reasons,
            pnl=proceeds - cost, return_pct=(fill / pos.entry_price - 1) * 100,
            holding_days=i - pos.entry_index,
            news_headline=pos.news_headline, entry_rsi=pos.entry_rsi,
            entry_ma_short=pos.entry_ma_short, entry_ma_long=pos.entry_ma_long,
        )
        trades.append(trade)
        last_exit_index[symbol] = i

    def open_position(symbol: str, price: float, ts, i: int, reasons: list,
                      equity: float, news_headline: str = ""):
        nonlocal cash
        if cfg.sizing_mode == "all":
            budget = cash
        elif cfg.sizing_mode == "dollar":
            budget = min(cash, cfg.sizing_value)
        else:  # pct of current equity, capped by available cash
            budget = min(cash, equity * cfg.sizing_value / 100.0)
        budget -= cfg.commission
        fill = price * (1 + slip_fn(symbol, ts))
        if budget < 1.0 or fill <= 0:
            return
        shares = budget / fill
        cash -= shares * fill + cfg.commission
        sig = signals[symbol]
        positions[symbol] = _Position(
            shares=shares, entry_price=fill, entry_date=ts, entry_index=i,
            reasons=reasons, peak_close=fill,
            news_headline=news_headline,
            entry_rsi=float(sig.rsi.loc[ts]) if ts in sig.rsi.index else float("nan"),
            entry_ma_short=float(sig.ma_short.loc[ts]) if ts in sig.ma_short.index else float("nan"),
            entry_ma_long=float(sig.ma_long.loc[ts]) if ts in sig.ma_long.index else float("nan"),
        )

    for i, ts in enumerate(calendar):
        if should_stop is not None and should_stop():
            raise CancelledError()
        if progress is not None and (i % 25 == 0 or i == n_days - 1):
            progress(i + 1, n_days)

        bars_today = {
            s: signals[s].bars.loc[ts] for s in symbols
            if ts in signals[s].bars.index
        }

        # ---- 1. fill orders queued for today's open --------------------------
        still_pending = []
        day_actions = []
        for order in pending:
            sym = order["symbol"]
            row = bars_today.get(sym)
            if row is None:            # halted / no bar today: keep waiting
                still_pending.append(order)
                continue
            open_px = float(row["Open"])
            if order["side"] == "sell":
                if sym in positions:
                    close_position(sym, open_px, ts, i, order["reasons"])
                    day_actions.append(f"SELL {sym} @ open")
            else:
                if sym not in positions and len(positions) < cfg.max_positions:
                    equity_now = cash + sum(
                        p.shares * float(bars_today[s]["Open"]) if s in bars_today
                        else p.shares * p.peak_close
                        for s, p in positions.items()
                    )
                    open_position(sym, open_px, ts, i, order["reasons"], equity_now,
                                  news_headline=order.get("news_headline", ""))
                    if sym in positions:
                        day_actions.append(f"BUY {sym} @ open")
        pending = still_pending

        # ---- 2. mark to market on today's close ------------------------------
        position_value = 0.0
        for sym, pos in positions.items():
            row = bars_today.get(sym)
            if row is not None:
                close_px = float(row["Close"])
                pos.peak_close = max(pos.peak_close, close_px)
                position_value += pos.shares * close_px
            else:
                position_value += pos.shares * pos.peak_close
        equity = cash + position_value

        # ---- 3. after the close: exit signals on today's data ----------------
        queued_sells = {o["symbol"] for o in pending if o["side"] == "sell"}
        for sym in list(positions):
            if sym in queued_sells:
                continue
            row = bars_today.get(sym)
            if row is None:
                continue
            pos = positions[sym]
            close_px = float(row["Close"])
            reasons = []
            if bool(sell_votes[sym].loc[ts]):
                reasons += firing_reasons(signals[sym], cfg.sell_strategies, ts, "sell", cfg)
            if cfg.stop_loss_pct > 0 and close_px <= pos.entry_price * (1 - cfg.stop_loss_pct / 100):
                reasons.append(f"Stop loss −{cfg.stop_loss_pct:g}%")
            if cfg.take_profit_pct > 0 and close_px >= pos.entry_price * (1 + cfg.take_profit_pct / 100):
                reasons.append(f"Take profit +{cfg.take_profit_pct:g}%")
            if cfg.trailing_stop_pct > 0 and close_px <= pos.peak_close * (1 - cfg.trailing_stop_pct / 100):
                reasons.append(f"Trailing stop −{cfg.trailing_stop_pct:g}% off peak")
            if cfg.max_holding_days > 0 and i - pos.entry_index >= cfg.max_holding_days:
                reasons.append(f"Max hold {cfg.max_holding_days}d")
            if not reasons:
                continue
            if cfg.sell_execution == EXEC_CLOSE:
                close_position(sym, close_px, ts, i, reasons)
                day_actions.append(f"SELL {sym} @ close")
                equity = cash + sum(
                    p.shares * float(bars_today[s]["Close"]) if s in bars_today
                    else p.shares * p.peak_close
                    for s, p in positions.items()
                )
            else:
                pending.append({"symbol": sym, "side": "sell", "reasons": reasons})

        # ---- 4. after the close: entry signals on today's data ---------------
        queued = {o["symbol"] for o in pending}
        n_open_or_queued = len(positions) + sum(
            1 for o in pending if o["side"] == "buy"
        )
        for sym in symbols:
            if (sym in positions or sym in queued
                    or n_open_or_queued >= cfg.max_positions):
                continue
            if ts not in signals[sym].bars.index or not bool(buy_votes[sym].loc[ts]):
                continue
            if cfg.cooldown_days > 0 and sym in last_exit_index:
                if i - last_exit_index[sym] < cfg.cooldown_days:
                    continue
            reasons = firing_reasons(signals[sym], cfg.buy_strategies, ts, "buy", cfg)
            headline = signals[sym].news_by_day.get(ts, {}).get("headline", "")
            if cfg.buy_execution == EXEC_CLOSE:
                open_position(sym, float(bars_today[sym]["Close"]), ts, i, reasons,
                              equity, news_headline=headline)
                if sym in positions:
                    day_actions.append(f"BUY {sym} @ close")
                    n_open_or_queued += 1
                    equity = cash + sum(
                        p.shares * float(bars_today[s]["Close"]) if s in bars_today
                        else p.shares * p.peak_close
                        for s, p in positions.items()
                    )
            else:
                pending.append({"symbol": sym, "side": "buy", "reasons": reasons,
                                "news_headline": headline})
                n_open_or_queued += 1

        # ---- 5. record the day ------------------------------------------------
        daily_rows.append({
            "date": ts, "equity": equity, "cash": cash,
            "n_positions": len(positions),
            "exposure": 0.0 if equity <= 0 else (equity - cash) / equity,
        })
        if record_replay:
            replay.append(_replay_frame(ts, i, cfg, signals, bars_today, buy_votes,
                                        sell_votes, positions, cash, equity, day_actions))

    # Liquidate whatever is still open at the last close so metrics are honest.
    final_ts = calendar[-1]
    for sym in list(positions):
        closes = signals[sym].bars.loc[:final_ts, "Close"]  # never past the window
        close_position(sym, float(closes.iloc[-1]), final_ts, n_days - 1,
                       ["End of backtest"])
    final_equity = cash
    if daily_rows:
        daily_rows[-1]["equity"] = final_equity
        daily_rows[-1]["cash"] = cash
        daily_rows[-1]["n_positions"] = 0
        daily_rows[-1]["exposure"] = 0.0
    running = cfg.starting_capital
    for t in trades:
        running += t.pnl
        t.equity_after = running

    daily = pd.DataFrame(daily_rows).set_index("date")
    daily["benchmark"] = _benchmark_curve(benchmark_bars, daily.index,
                                          cfg.starting_capital)

    metrics = compute_metrics(daily, trades, cfg)
    per_symbol = _per_symbol_stats(trades)
    return BacktestResult(config=cfg, trades=trades, daily=daily,
                          metrics=metrics, replay=replay, per_symbol=per_symbol)


def _benchmark_curve(bench: "pd.DataFrame | None", index, capital: float) -> pd.Series:
    if bench is None or bench.empty:
        return pd.Series(float("nan"), index=index)
    closes = bench["Close"].reindex(index).ffill()
    first = closes.dropna()
    if first.empty:
        return pd.Series(float("nan"), index=index)
    return capital * closes / first.iloc[0]


def _replay_frame(ts, i, cfg, signals, bars_today, buy_votes, sell_votes,
                  positions, cash, equity, actions) -> dict:
    per_symbol = {}
    for sym, row in bars_today.items():
        sig = signals[sym]
        verdict = sig.news_by_day.get(ts)
        per_symbol[sym] = {
            "close": round(float(row["Close"]), 2),
            "ma_short": _rnd(sig.ma_short.get(ts)),
            "ma_long": _rnd(sig.ma_long.get(ts)),
            "rsi": _rnd(sig.rsi.get(ts), 1),
            "news": (f"{verdict['signal']} · {verdict['event_type']} · "
                     f"imp {verdict['importance']} — {verdict['headline'][:70]}"
                     if verdict else ""),
            "buy_vote": bool(buy_votes[sym].loc[ts]),
            "sell_vote": bool(sell_votes[sym].loc[ts]),
            "held": sym in positions,
        }
    return {
        "date": str(ts.date()), "i": i, "equity": round(equity, 2),
        "cash": round(cash, 2), "positions": sorted(positions),
        "actions": actions, "symbols": per_symbol,
    }


def _rnd(v, nd=2):
    try:
        return None if v is None or pd.isna(v) else round(float(v), nd)
    except (TypeError, ValueError):
        return None


def _per_symbol_stats(trades: list) -> dict:
    out: dict = {}
    for t in trades:
        d = out.setdefault(t.symbol, {"trades": 0, "wins": 0, "pnl": 0.0, "returns": []})
        d["trades"] += 1
        d["wins"] += 1 if t.pnl > 0 else 0
        d["pnl"] += t.pnl
        d["returns"].append(t.return_pct)
    for sym, d in out.items():
        rets = d.pop("returns")
        d["win_rate"] = 100.0 * d["wins"] / d["trades"] if d["trades"] else 0.0
        d["avg_return"] = sum(rets) / len(rets) if rets else 0.0
        d["pnl"] = round(d["pnl"], 2)
    return out
