"""Cross-sectional normalization (applied at SCORING time, never baked into
stored features — raw values stay raw in the PIT store, so recalibrating
normalization can never corrupt history).

All functions operate on one feature column across the day's universe
(index = symbol) and preserve NaN: a symbol that couldn't produce a value
contributes nothing and is never fabricated into the distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize(series: pd.Series, lower_q: float = 0.02,
              upper_q: float = 0.98) -> pd.Series:
    """Clamp the tails to the given quantiles. Fat tails are real in market
    data (one 900% penny-stock return would otherwise own the z-scale)."""
    valid = series.dropna()
    if valid.empty:
        return series
    low, high = valid.quantile(lower_q), valid.quantile(upper_q)
    return series.clip(lower=low, upper=high)


def zscore(series: pd.Series, lower_q: float = 0.02,
           upper_q: float = 0.98) -> pd.Series:
    """Winsorized cross-sectional z-score. Degenerate columns (constant, or
    fewer than 3 observations) carry no cross-sectional information and map
    to 0 (neutral) for their non-NaN symbols rather than exploding."""
    clipped = winsorize(series, lower_q, upper_q)
    valid = clipped.dropna()
    if len(valid) < 3:
        return pd.Series(np.where(series.notna(), 0.0, np.nan), index=series.index)
    std = float(valid.std())
    if not np.isfinite(std) or std == 0.0:
        return pd.Series(np.where(series.notna(), 0.0, np.nan), index=series.index)
    return (clipped - float(valid.mean())) / std


def percentile(series: pd.Series) -> pd.Series:
    """Cross-sectional percentile rank, 0..100 (NaN preserved)."""
    return series.rank(pct=True) * 100.0


def directed(series: pd.Series, higher_is_better: bool | None) -> pd.Series:
    """Orient a normalized column so that positive = good. Direction-less
    (contextual) features have no orientation and return all-NaN — the
    scorer excludes them."""
    if higher_is_better is None:
        return pd.Series(np.nan, index=series.index)
    return series if higher_is_better else -series
