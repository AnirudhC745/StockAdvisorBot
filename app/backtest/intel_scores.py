"""Intel-score history for backtests (Milestone 15).

Two sources, merged with a strict precedence:

  * The POINT-IN-TIME STORE — real scores exactly as they were computed on
    their as_of day. Always wins.
  * RECONSTRUCTION — for dates before the PIT store existed, bar-derived
    pillars can be recomputed as-of each date (they are causal functions
    of bars, ADR 0013) and scored with the SAME composite scorer. These
    scores see only the bar-derived pillars — no news/fundamentals/
    earnings history exists to score — so they are clearly FLAGGED and
    reported; a backtest over them tests the technical composite, not the
    full one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from app.intel.data.pit import PointInTimeStore

SCORE_COLUMN = "intel_score"


def pit_score_history(pit: PointInTimeStore,
                      symbols: Iterable[str] | None = None,
                      ) -> dict[str, pd.Series]:
    """{symbol: score Series indexed by as_of} from scores/composite."""
    long = pit.history("scores", "composite")
    if long.empty or SCORE_COLUMN not in long.columns:
        return {}
    wanted = set(symbols) if symbols is not None else None
    out: dict[str, pd.Series] = {}
    for symbol, group in long.groupby(level=0):
        if wanted is not None and symbol not in wanted:
            continue
        series = pd.Series(group[SCORE_COLUMN].to_numpy(),
                           index=pd.DatetimeIndex(group["as_of"]),
                           name=SCORE_COLUMN).sort_index()
        out[str(symbol)] = series[~series.index.duplicated(keep="last")]
    return out


def reconstructed_score_history(bars: Mapping[str, pd.DataFrame],
                                dates: Iterable, *,
                                benchmark_close: pd.Series | None = None,
                                sector_by_symbol: Mapping[str, str] | None = None,
                                ) -> dict[str, pd.Series]:
    """Bar-derived composite scores recomputed as-of each date. Slow by
    nature (every engine × every date) — offline research tooling."""
    from app.intel.core.config import load_config
    from app.intel.features import registry as feature_registry
    from app.intel.scoring.composite import CompositeScorer
    from app.intel.scoring.ml.dataset import reconstruct_features

    features = reconstruct_features(bars, dates,
                                    benchmark_close=benchmark_close,
                                    sector_by_symbol=sector_by_symbol)
    if features.empty:
        return {}
    scorer = CompositeScorer(load_config(path=None),
                             feature_registry.all_specs())
    rows: dict[str, dict] = {}
    for as_of, cross_section in features.groupby(level="as_of"):
        cards = scorer.score(cross_section.droplevel("as_of"),
                             as_of=pd.Timestamp(as_of))
        for card in cards:
            if pd.notna(card.total):
                rows.setdefault(card.symbol, {})[pd.Timestamp(as_of)] = \
                    card.total
    return {symbol: pd.Series(values, name=SCORE_COLUMN).sort_index()
            for symbol, values in rows.items()}


def build_score_history(pit: PointInTimeStore | None,
                        bars: Mapping[str, pd.DataFrame], *,
                        reconstruct_dates: Iterable | None = None,
                        benchmark_close: pd.Series | None = None,
                        sector_by_symbol: Mapping[str, str] | None = None,
                        ) -> tuple[dict[str, pd.Series], dict]:
    """Merged per-symbol score history + a provenance report the UI/CLI
    must surface: reconstructed dates are NOT full-composite scores."""
    real = pit_score_history(pit, bars.keys()) if pit is not None else {}
    real_dates: set[pd.Timestamp] = set()
    for series in real.values():
        real_dates.update(series.index)

    reconstructed: dict[str, pd.Series] = {}
    rec_dates: list[pd.Timestamp] = []
    if reconstruct_dates is not None:
        todo = [pd.Timestamp(d) for d in reconstruct_dates
                if pd.Timestamp(d) not in real_dates]   # the real thing wins
        if todo:
            reconstructed = reconstructed_score_history(
                bars, todo, benchmark_close=benchmark_close,
                sector_by_symbol=sector_by_symbol)
            rec_dates = sorted(todo)

    merged: dict[str, pd.Series] = {}
    for symbol in set(real) | set(reconstructed):
        pieces = [s for s in (reconstructed.get(symbol), real.get(symbol))
                  if s is not None]
        combined = pd.concat(pieces).sort_index()
        merged[symbol] = combined[~combined.index.duplicated(keep="last")]

    provenance = {
        "pit_dates": len(real_dates),
        "reconstructed_dates": len(rec_dates),
        "reconstructed_span": ([str(rec_dates[0].date()),
                                str(rec_dates[-1].date())]
                               if rec_dates else None),
        "note": ("reconstructed scores cover bar-derived pillars only — "
                 "no payload-pillar history exists" if rec_dates else None),
    }
    return merged, provenance
