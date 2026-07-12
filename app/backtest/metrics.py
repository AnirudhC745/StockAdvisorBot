"""Performance statistics for a completed backtest.

All ratios use daily returns annualized over 252 trading days and a 0%
risk-free rate (documented, deterministic). Benchmark-relative numbers are
NaN-safe: with no benchmark data they simply report None instead of failing.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def compute_metrics(daily: pd.DataFrame, trades: list, cfg) -> dict:
    equity = daily["equity"]
    start_cap = cfg.starting_capital
    final = float(equity.iloc[-1])
    n_days = len(equity)
    years = max(n_days / TRADING_DAYS, 1e-9)

    rets = equity.pct_change().dropna()
    total_return = (final / start_cap - 1) * 100
    cagr = ((final / start_cap) ** (1 / years) - 1) * 100 if final > 0 else -100.0
    vol = float(rets.std() * np.sqrt(TRADING_DAYS) * 100) if len(rets) > 1 else 0.0

    sharpe = _ratio(rets.mean(), rets.std())
    downside = rets[rets < 0]
    sortino = _ratio(rets.mean(), downside.std() if len(downside) > 1 else np.nan)

    dd, max_dd, longest_dd, recovery = _drawdown(equity)

    # --- benchmark-relative ---
    bench = daily.get("benchmark")
    bench_return = alpha = info_ratio = None
    if bench is not None and bench.notna().any():
        b = bench.dropna()
        bench_return = (float(b.iloc[-1]) / float(b.iloc[0]) - 1) * 100
        bench_cagr = ((float(b.iloc[-1]) / float(b.iloc[0])) ** (1 / years) - 1) * 100
        alpha = cagr - bench_cagr
        excess = (rets - bench.pct_change()).dropna()
        info_ratio = _ratio(excess.mean(), excess.std())

    # --- trade stats ---
    pnls = np.array([t.pnl for t in trades])
    rets_pct = np.array([t.return_pct for t in trades])
    holds = np.array([t.holding_days for t in trades])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()

    return {
        "final_value": final,
        "total_return_pct": total_return,
        "cagr_pct": cagr,
        "benchmark_return_pct": bench_return,
        "alpha_pct": alpha,
        "max_drawdown_pct": max_dd,
        "longest_drawdown_days": longest_dd,
        "recovery_days": recovery,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": (cagr / abs(max_dd)) if max_dd else None,
        "information_ratio": info_ratio,
        "volatility_pct": vol,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else (None if gross_win == 0 else float("inf")),
        "total_trades": len(trades),
        "win_rate_pct": 100.0 * len(wins) / len(trades) if trades else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "largest_gain_pct": float(rets_pct.max()) if len(rets_pct) else 0.0,
        "largest_loss_pct": float(rets_pct.min()) if len(rets_pct) else 0.0,
        "avg_holding_days": float(holds.mean()) if len(holds) else 0.0,
        "exposure_pct": float(daily["exposure"].mean() * 100),
        "avg_cash_pct": float((daily["cash"] / daily["equity"]).clip(0, 1).mean() * 100),
        "drawdown_series": dd,  # pd.Series, for the drawdown chart
    }


def _ratio(mean, std) -> "float | None":
    if std is None or not np.isfinite(std) or std == 0:
        return None
    return float(mean / std * np.sqrt(TRADING_DAYS))


def _drawdown(equity: pd.Series):
    """(drawdown series %, max dd %, longest dd in days, recovery days).

    Longest drawdown = most trading days spent below a prior peak; recovery =
    days from the deepest trough back to a new peak (None if never recovered).
    """
    peak = equity.cummax()
    dd = (equity / peak - 1) * 100
    max_dd = float(dd.min())

    below = dd < 0
    longest = current = 0
    for flag in below:
        current = current + 1 if flag else 0
        longest = max(longest, current)

    recovery = None
    if max_dd < 0:
        trough_pos = int(dd.to_numpy().argmin())
        after = dd.iloc[trough_pos:]
        recovered = after[after >= 0]
        if not recovered.empty:
            recovery = int(after.index.get_loc(recovered.index[0]))
    return dd, max_dd, longest, recovery


def regime_breakdown(daily: pd.DataFrame) -> "dict | None":
    """Bull / bear / sideways performance split, classified on the BENCHMARK
    (not the strategy) so the labels aren't self-referential: bull = benchmark
    above its 100-day SMA and up >5% over the trailing quarter, bear = below
    and down >5%, sideways = everything else."""
    bench = daily.get("benchmark")
    if bench is None or bench.dropna().empty:
        return None
    b = bench.ffill()
    sma100 = b.rolling(100).mean()
    q_ret = b.pct_change(63) * 100
    regime = pd.Series("sideways", index=daily.index)
    regime[(b > sma100) & (q_ret > 5)] = "bull"
    regime[(b < sma100) & (q_ret < -5)] = "bear"

    strat_rets = daily["equity"].pct_change()
    out = {}
    for name in ("bull", "bear", "sideways"):
        mask = regime == name
        r = strat_rets[mask].dropna()
        out[name] = {
            "days": int(mask.sum()),
            "annualized_pct": float(r.mean() * TRADING_DAYS * 100) if len(r) else 0.0,
        }
    return out
