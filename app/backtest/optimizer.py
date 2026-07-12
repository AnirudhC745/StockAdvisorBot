"""Parameter optimization: grid search, walk-forward validation, Monte Carlo.

The grid fetches data ONCE (runner.prepare_data) and re-derives signals per
combination — indicator math is vectorized pandas, so hundreds of combos run
in seconds. Walk-forward re-tests each combo's out-of-sample window to expose
overfitting; Monte Carlo bootstraps the realized trades under randomized
ordering and costs to put confidence bands around the headline number.
"""

import itertools
import logging
import time
from dataclasses import dataclass, field

import numpy as np

from app.backtest.config import BacktestConfig
from app.backtest.engine import CancelledError, run_backtest
from app.backtest.signals import build_symbol_signals

log = logging.getLogger(__name__)


@dataclass
class GridSpec:
    """Which parameter values to sweep. Empty list = keep the base value."""
    ma_pairs: list = field(default_factory=list)        # [(short, long), ...]
    rsi_windows: list = field(default_factory=list)
    rsi_oversold: list = field(default_factory=list)
    rsi_overbought: list = field(default_factory=list)
    news_importance: list = field(default_factory=list)
    news_confidence: list = field(default_factory=list)
    analyst_thresholds: list = field(default_factory=list)

    def combos(self, base: BacktestConfig) -> list[dict]:
        axes = [
            ("ma", self.ma_pairs or [(base.ma_short_window, base.ma_long_window)]),
            ("rsi_w", self.rsi_windows or [base.rsi_window]),
            ("rsi_lo", self.rsi_oversold or [base.rsi_oversold]),
            ("rsi_hi", self.rsi_overbought or [base.rsi_overbought]),
            ("news_imp", self.news_importance or [base.news_min_importance]),
            ("news_conf", self.news_confidence or [base.news_min_confidence]),
            ("analyst", self.analyst_thresholds or [base.analyst_threshold_pct]),
        ]
        names = [n for n, _ in axes]
        out = []
        for values in itertools.product(*(v for _, v in axes)):
            combo = dict(zip(names, values))
            if combo["ma"][0] >= combo["ma"][1]:
                continue  # short MA must be shorter than long MA
            if combo["rsi_lo"] >= combo["rsi_hi"]:
                continue
            out.append(combo)
        return out


def apply_combo(base: BacktestConfig, combo: dict) -> BacktestConfig:
    cfg = BacktestConfig.from_dict(base.to_dict())
    cfg.ma_short_window, cfg.ma_long_window = combo["ma"]
    cfg.rsi_window = combo["rsi_w"]
    cfg.rsi_oversold = combo["rsi_lo"]
    cfg.rsi_overbought = combo["rsi_hi"]
    cfg.news_min_importance = combo["news_imp"]
    cfg.news_min_confidence = combo["news_conf"]
    cfg.analyst_threshold_pct = combo["analyst"]
    return cfg


def combo_label(combo: dict) -> str:
    return (f"MA {combo['ma'][0]}/{combo['ma'][1]} · "
            f"RSI {combo['rsi_w']} ({combo['rsi_lo']:g}/{combo['rsi_hi']:g})")


def run_grid(
    base: BacktestConfig,
    spec: GridSpec,
    prepared,                     # from runner.prepare_data — fetched ONCE
    progress=None,                # callable(done, total, eta_seconds)
    should_stop=None,
    walk_forward: bool = False,
    train_fraction: float = 0.7,
    top_n: int = 100,
) -> list[dict]:
    """Backtest every combo; return rows sorted by return, best first.

    With walk_forward=True each combo is additionally re-run on the held-out
    test window; rows gain test metrics plus an `overfit` flag when in-sample
    results don't survive out-of-sample.
    """
    bars, bench, news, _report = prepared
    if not bars:
        raise ValueError("No price data loaded.")
    combos = spec.combos(base)
    total = len(combos)

    split_ts = None
    if walk_forward:
        calendar = sorted(set().union(*(df.index for df in bars.values())))
        split_ts = calendar[int(len(calendar) * train_fraction)]

    rows = []
    started = time.monotonic()
    for done, combo in enumerate(combos, start=1):
        if should_stop is not None and should_stop():
            raise CancelledError()
        cfg = apply_combo(base, combo)
        signals = {
            sym: build_symbol_signals(sym, df, cfg, news.get(sym))
            for sym, df in bars.items()
        }
        row = {"combo": combo, "label": combo_label(combo)}
        try:
            res = run_backtest(cfg, signals, bench, record_replay=False,
                               date_end=split_ts if walk_forward else None)
            row.update(_summary(res, prefix=""))
            if walk_forward:
                test = run_backtest(cfg, signals, bench, record_replay=False,
                                    date_start=split_ts)
                row.update(_summary(test, prefix="test_"))
                row["overfit"] = _looks_overfit(row)
        except ValueError:
            continue
        rows.append(row)
        if progress is not None:
            elapsed = time.monotonic() - started
            eta = elapsed / done * (total - done)
            progress(done, total, eta)

    rows.sort(key=lambda r: r.get("return_pct", -1e9), reverse=True)
    return rows[:top_n]


def _summary(res, prefix: str) -> dict:
    m = res.metrics
    bench = m.get("benchmark_return_pct")
    out = {
        "return_pct": m["total_return_pct"],
        "cagr_pct": m["cagr_pct"],
        "sharpe": m["sharpe"],
        "max_dd_pct": m["max_drawdown_pct"],
        "win_rate_pct": m["win_rate_pct"],
        "trades": m["total_trades"],
        "vs_benchmark_pct": (m["total_return_pct"] - bench) if bench is not None else None,
    }
    return {prefix + k: v for k, v in out.items()}


def _looks_overfit(row: dict) -> bool:
    """In-sample shines, out-of-sample doesn't: flag combos whose held-out
    window loses money or keeps under a quarter of the in-sample edge.
    Compared on CAGR so the shorter test window isn't penalized for length."""
    train, test = row.get("cagr_pct"), row.get("test_cagr_pct")
    if train is None or test is None or train <= 0:
        return False
    return test < 0 or test < 0.25 * train


def monte_carlo(trades: list, cfg: BacktestConfig, n_sims: int = 500,
                seed: int = 7) -> "dict | None":
    """Bootstrap the realized trades to put uncertainty bands on the result.

    Each simulation resamples the trade RETURN sequence with replacement
    (randomized order + composition), then perturbs each trade with extra
    slippage (0..2x configured) and a commission jitter — i.e. the same
    strategy under slightly different execution luck. Seeded => reproducible.
    """
    if len(trades) < 5:
        return None
    rng = np.random.default_rng(seed)
    rets = np.array([t.return_pct / 100.0 for t in trades])
    # Average capital fraction a single trade actually moved.
    fracs = np.array([
        (t.shares * t.entry_price) / max(t.equity_after - t.pnl, 1e-9)
        for t in trades
    ])
    frac = float(np.clip(np.median(fracs), 0.01, 1.0))
    slip = cfg.slippage_pct / 100.0
    comm_frac = cfg.commission / max(cfg.starting_capital, 1.0)

    finals = np.empty(n_sims)
    for k in range(n_sims):
        sample = rng.choice(rets, size=len(rets), replace=True)
        extra_slip = rng.uniform(0, 2 * slip, size=len(rets))
        equity = 1.0
        for r, es in zip(sample, extra_slip):
            equity *= 1 + frac * (r - 2 * es) - comm_frac
            if equity <= 0:
                equity = 0.0
                break
        finals[k] = equity
    finals *= cfg.starting_capital

    pct = np.percentile(finals, [5, 25, 50, 75, 95])
    return {
        "n_sims": n_sims,
        "p5": float(pct[0]), "p25": float(pct[1]), "p50": float(pct[2]),
        "p75": float(pct[3]), "p95": float(pct[4]),
        "prob_loss_pct": float((finals < cfg.starting_capital).mean() * 100),
        "avg_position_fraction_pct": frac * 100,
    }
