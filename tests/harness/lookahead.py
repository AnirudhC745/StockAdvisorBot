"""Truncation-invariance harness — the platform's no-look-ahead gate.

The invariant (generalizing app/backtest's proven trick): for a causal
computation, the value at bar t must be identical whether computed over the
full history or over history truncated at t. If dropping FUTURE bars changes
a PAST value, the computation is leaking the future.

Applied to every FeatureEngine from Milestone 3 onward. Right-truncation only
— left-truncation legitimately changes recursive estimators like EWM, and is
out of scope for this invariant.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

ComputeFn = Callable[[pd.DataFrame], "pd.Series | pd.DataFrame"]


def _as_frame(out, n_expected: int, context: str) -> pd.DataFrame:
    if isinstance(out, pd.Series):
        out = out.to_frame(out.name or "value")
    if not isinstance(out, pd.DataFrame):
        raise TypeError(f"{context}: compute must return a Series or DataFrame, got {type(out).__name__}")
    if len(out) != n_expected:
        raise AssertionError(
            f"{context}: output has {len(out)} rows for {n_expected} input bars — "
            "features must align 1:1 to the bar index")
    return out


def assert_no_lookahead(
    compute: ComputeFn,
    bars: pd.DataFrame,
    *,
    check_points: int = 8,
    min_history: int = 30,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    """Raise AssertionError (naming every offending bar/column) if `compute`
    is not truncation-invariant over `bars`.

    compute: pure function (bars) -> Series/DataFrame aligned to bars' index.
    check_points: how many truncation points to probe (spread over
        [min_history, len(bars)-1], always including the final bar).
    """
    n = len(bars)
    if n <= min_history + 1:
        raise ValueError(f"need more than {min_history + 1} bars to probe (got {n})")

    full = _as_frame(compute(bars), n, "full-history compute")
    points = sorted(set(np.linspace(min_history, n - 1, check_points).astype(int)))

    offenses: list[str] = []
    for t in points:
        truncated = _as_frame(compute(bars.iloc[: t + 1]), t + 1, f"compute truncated at bar {t}")
        if list(truncated.columns) != list(full.columns):
            raise AssertionError(
                f"columns changed under truncation at bar {t}: "
                f"{list(full.columns)} vs {list(truncated.columns)}")
        row_full = full.iloc[t]
        row_trunc = truncated.iloc[-1]
        for col in full.columns:
            a, b = float(row_full[col]), float(row_trunc[col])
            if np.isnan(a) and np.isnan(b):
                continue
            if not np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
                offenses.append(f"bar {t} ({bars.index[t].date()}), column {col!r}: "
                                f"full={a!r} vs truncated={b!r}")

    if offenses:
        listing = "\n  ".join(offenses[:20])
        more = f"\n  … and {len(offenses) - 20} more" if len(offenses) > 20 else ""
        raise AssertionError(
            f"LOOK-AHEAD DETECTED — value at bar t changed when future bars were "
            f"removed ({len(offenses)} offense(s)):\n  {listing}{more}")
