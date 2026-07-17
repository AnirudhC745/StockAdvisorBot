"""Walk-forward backtesting (Milestone 15) — the M13 purged-split harness
re-used at the portfolio level.

Each fold trades ONLY inside its validation window (indicators still warm
up on earlier bars — the engine's date_start semantics), so consecutive
folds are chronologically disjoint out-of-sample slices. The purge/embargo
gap between a fold's training span and its window is inherited from
`purged_walk_forward`, which enforces embargo >= horizon.
"""

from __future__ import annotations

import pandas as pd

from app.backtest.config import BacktestConfig
from app.backtest.engine import BacktestResult, run_backtest
from app.intel.scoring.ml.validate import purged_walk_forward


def run_walk_forward(cfg: BacktestConfig, signals: dict,
                     benchmark_bars: "pd.DataFrame | None" = None, *,
                     n_splits: int = 4, horizon_bars: int = 21,
                     should_stop=None) -> list[dict]:
    """-> per-fold [{fold, start, end, result}] over purged validation
    windows. Fold results are independent runs (capital resets each fold —
    comparability over compounding)."""
    calendar = sorted(set().union(
        *(signals[s].bars.index for s in cfg.symbols if s in signals)))
    if not calendar:
        raise ValueError("No symbols with price history to walk forward.")
    splits = purged_walk_forward(calendar, n_splits=n_splits,
                                 horizon_bars=horizon_bars)
    folds = []
    for k, split in enumerate(splits):
        result: BacktestResult = run_backtest(
            cfg, signals, benchmark_bars, should_stop=should_stop,
            record_replay=False,
            date_start=split.val_dates[0], date_end=split.val_dates[-1])
        folds.append({"fold": k,
                      "start": str(split.val_dates[0].date()),
                      "end": str(split.val_dates[-1].date()),
                      "result": result})
    return folds
