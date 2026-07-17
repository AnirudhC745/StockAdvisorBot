"""Forward excess-return labels (ARCHITECTURE §13 Phase A).

The label for (as_of=t, symbol) is the symbol's t+1-open → t+1+H-open
return minus the benchmark's over the SAME positional window on ITS OWN
calendar — entry at the NEXT session's open is what makes the label honest
(a signal computed after Monday's close cannot be traded at Monday's
prices). Symbols/dates without enough future bars stay NaN and are dropped
(and counted) by the dataset builder — the recent tail is unlabeled, never
guessed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

#: ~1 trading month — the meta-model's prediction horizon.
DEFAULT_HORIZON_BARS = 21
DEFAULT_BINS = 5


def _naive_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_localize(None) if index.tz is not None else index


def forward_open_return_pct(opens: pd.Series, as_of: pd.Timestamp,
                            horizon_bars: int) -> float:
    """Entry = first open STRICTLY AFTER as_of; exit = the open
    `horizon_bars` sessions later. NaN when the future isn't there yet."""
    if opens is None or opens.empty:
        return math.nan
    index = _naive_index(opens.index)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_localize(None)
    entry_pos = index.searchsorted(as_of, side="right")
    exit_pos = entry_pos + horizon_bars
    if exit_pos >= len(opens):
        return math.nan
    entry = float(opens.iloc[entry_pos])
    exit_ = float(opens.iloc[exit_pos])
    if not (math.isfinite(entry) and math.isfinite(exit_)) or entry <= 0:
        return math.nan
    return (exit_ / entry - 1.0) * 100.0


def forward_excess_returns(bars: Mapping[str, pd.DataFrame],
                           bench_open: pd.Series,
                           dates: Iterable[pd.Timestamp | str],
                           horizon_bars: int = DEFAULT_HORIZON_BARS,
                           ) -> pd.Series:
    """Long series indexed (as_of, symbol): symbol forward open-to-open
    return minus the benchmark's, in pct points. `bench_open` must be the
    benchmark's OPEN series — closes would mismatch the entry mechanics."""
    out: dict[tuple[pd.Timestamp, str], float] = {}
    for raw in dates:
        as_of = pd.Timestamp(raw)
        bench_ret = forward_open_return_pct(bench_open, as_of, horizon_bars)
        for symbol, frame in bars.items():
            opens = frame.get("Open")
            sym_ret = (forward_open_return_pct(opens, as_of, horizon_bars)
                       if opens is not None else math.nan)
            value = (sym_ret - bench_ret
                     if math.isfinite(sym_ret) and math.isfinite(bench_ret)
                     else math.nan)
            out[(as_of, symbol)] = value
    series = pd.Series(out, name="excess_ret_pct")
    series.index.names = ["as_of", "symbol"]
    return series


def quantile_bin(excess: pd.Series, bins: int = DEFAULT_BINS) -> pd.Series:
    """Per-date cross-sectional bin 0..bins-1 (bins-1 = strongest). Rank-
    based (deterministic, tie-stable) rather than qcut — degenerate
    cross-sections can't blow up. NaN labels stay NaN."""
    def _bin_one_date(group: pd.Series) -> pd.Series:
        valid = group.dropna()
        if valid.empty:
            return pd.Series(np.nan, index=group.index)
        ranks = valid.rank(method="first") - 1
        binned = np.floor(ranks / len(valid) * bins).clip(0, bins - 1)
        return binned.reindex(group.index)

    out = excess.groupby(level="as_of", group_keys=False).apply(_bin_one_date)
    return out.rename("label_bin")
