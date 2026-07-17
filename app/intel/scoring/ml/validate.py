"""Purged walk-forward validation (ARCHITECTURE §13 Phase A).

Chronological, expanding-window splits over the dataset's sampled dates,
with the two protections financial CV cannot skip:

  * PURGE — a training date whose forward-label window [t+1, t+1+H]
    reaches into the validation window would let the model train on its
    own validation future. Training dates within `horizon` positions of
    the validation start are dropped.
  * EMBARGO — extra positions dropped beyond the purge, absorbing serial
    correlation that leaks around the hard boundary. Enforced >= horizon
    (ROADMAP M13: "embargo >= label horizon").

Positions are measured on the SAMPLED date grid (PIT partitions are
business days), not calendar days — the label windows live on that grid.
The leak detector is a first-class citizen: tests construct a violating
split and assert it fires.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import pandas as pd

from app.intel.scoring.ml.labels import DEFAULT_HORIZON_BARS


@dataclass(frozen=True)
class Split:
    """One walk-forward fold. Dates are the dataset's as_of timestamps."""

    train_dates: tuple[pd.Timestamp, ...]
    val_dates: tuple[pd.Timestamp, ...]


def _sorted_unique(dates: Iterable) -> list[pd.Timestamp]:
    return sorted({pd.Timestamp(d) for d in dates})


def purged_walk_forward(dates: Iterable, *, n_splits: int = 4,
                        horizon_bars: int = DEFAULT_HORIZON_BARS,
                        embargo_bars: int | None = None) -> list[Split]:
    """Expanding-window folds: the last ~half of the date grid is cut into
    `n_splits` validation windows; each fold trains on everything at least
    `horizon + embargo` positions BEFORE its validation start. Folds whose
    purge leaves no training data are dropped (never silently under-purged)."""
    embargo = horizon_bars if embargo_bars is None else embargo_bars
    if embargo < horizon_bars:
        raise ValueError(
            f"embargo_bars ({embargo}) must be >= horizon_bars "
            f"({horizon_bars}) — a shorter embargo leaks the label window")
    grid = _sorted_unique(dates)
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    val_zone_start = len(grid) // 2
    val_zone = grid[val_zone_start:]
    if len(val_zone) < n_splits:
        raise ValueError(
            f"not enough dates ({len(grid)}) for {n_splits} validation folds")

    gap = horizon_bars + embargo
    fold_size = len(val_zone) // n_splits
    splits: list[Split] = []
    for k in range(n_splits):
        lo = val_zone_start + k * fold_size
        hi = (val_zone_start + (k + 1) * fold_size if k < n_splits - 1
              else len(grid))
        train_hi = lo - gap
        if train_hi <= 0:
            continue
        splits.append(Split(train_dates=tuple(grid[:train_hi]),
                            val_dates=tuple(grid[lo:hi])))
    if not splits:
        raise ValueError("purge+embargo consumed every fold — need more history")
    return splits


def embargo_violations(splits: Sequence[Split], all_dates: Iterable, *,
                       horizon_bars: int = DEFAULT_HORIZON_BARS,
                       ) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The leak detector: (train_date, val_date) pairs whose label windows
    overlap on the sampled grid — i.e. positional distance <= horizon.
    Empty list = clean. Runs over BOTH directions, so it also catches
    train-after-val constructions."""
    grid = _sorted_unique(all_dates)
    position = {d: i for i, d in enumerate(grid)}
    found = []
    for split in splits:
        for t in split.train_dates:
            for v in split.val_dates:
                p_t, p_v = position.get(t), position.get(v)
                if p_t is None or p_v is None:
                    raise ValueError(f"split date {t if p_t is None else v} "
                                     "not on the dataset's date grid")
                if abs(p_t - p_v) <= horizon_bars:
                    found.append((t, v))
    return found


def split_dates_summary(splits: Sequence[Split]) -> list[dict]:
    """JSON-able per-fold summary for the data card."""
    def _iso(ts: pd.Timestamp) -> str:
        return ts.date().isoformat() if isinstance(ts, (pd.Timestamp, dt.datetime)) \
            else str(ts)

    return [{"fold": i,
             "train": [_iso(s.train_dates[0]), _iso(s.train_dates[-1])],
             "train_n": len(s.train_dates),
             "val": [_iso(s.val_dates[0]), _iso(s.val_dates[-1])],
             "val_n": len(s.val_dates)}
            for i, s in enumerate(splits)]
