"""PIT dataset builder + CLI (ARCHITECTURE §13 Phase A, Milestone 13).

Training matrices come strictly from the point-in-time store — features
exactly as they were scored on their as_of day. Until the store accrues
history, BAR-DERIVED features may be *reconstructed* (they are causal
functions of bars, proven by the lookahead harness) and every such row is
flagged `reconstructed=True`. News / fundamentals / earnings / insider /
options features are NEVER reconstructed: no honest history of those
payloads exists, and a fabricated one would poison every model trained on
it.

CLI (notebook-free, ROADMAP M13 acceptance):

    python -m app.intel.scoring.ml.dataset --out DIR
        [--pit-root PATH] [--bars-root PATH] [--symbols S1,S2,...]
        [--horizon 21] [--bins 5] [--reconstruct-days N]
        [--splits 4] [--embargo N]

writes dataset.parquet, train.parquet / val.parquet (last purged fold),
and data_card.json (spans, coverage, label balance, leak check).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.intel.core.types import Capability
from app.intel.data.pit import PointInTimeStore
from app.intel.features import builtin as _builtin  # noqa: F401 — populates the registry
from app.intel.features import registry as feature_registry
from app.intel.features.base import SweepContext
from app.intel.scoring.ml.labels import (
    DEFAULT_BINS,
    DEFAULT_HORIZON_BARS,
    forward_excess_returns,
    quantile_bin,
)
from app.intel.scoring.ml.validate import (
    embargo_violations,
    purged_walk_forward,
    split_dates_summary,
)

LABEL_COLUMNS = ("excess_ret_pct", "label_bin", "reconstructed")


@dataclass(frozen=True)
class MLDataset:
    """frame: MultiIndex (as_of, symbol) × [features..., excess_ret_pct,
    label_bin, reconstructed]. Every row is labeled."""

    frame: pd.DataFrame
    feature_columns: tuple[str, ...]
    card: dict


def bar_derived_engines() -> tuple:
    """Engines whose ONLY requirement is daily bars — the reconstructable
    set. Payload engines are excluded by their own capability declarations."""
    return tuple(e for e in feature_registry.engines()
                 if e.requires() == Capability.DAILY_BARS)


def _truncate_bars(bars: Mapping[str, pd.DataFrame],
                   as_of: pd.Timestamp) -> dict[str, pd.DataFrame]:
    out = {}
    for symbol, frame in bars.items():
        index = frame.index
        cut = as_of.tz_localize(index.tz) if index.tz is not None else as_of
        pos = index.searchsorted(cut, side="right")
        if pos > 0:
            out[symbol] = frame.iloc[:pos]
    return out


def _truncate_series(series: pd.Series | None,
                     as_of: pd.Timestamp) -> pd.Series | None:
    """Engines take the sweep's word that context series are already as-of
    (that IS the sweep contract) — reconstruction must honor it here."""
    if series is None or series.empty:
        return None
    index = series.index
    cut = as_of.tz_localize(index.tz) if index.tz is not None else as_of
    pos = index.searchsorted(cut, side="right")
    return series.iloc[:pos] if pos > 0 else None


def features_from_pit(pit: PointInTimeStore,
                      dates: Iterable | None = None) -> pd.DataFrame:
    """Long frame of the stored feature history, MultiIndex (as_of, symbol).
    These rows are the real thing — reconstructed=False."""
    wanted = ({pd.Timestamp(d).date() for d in dates}
              if dates is not None else None)
    parts = []
    for day in pit.dates("features"):
        if wanted is not None and day not in wanted:
            continue
        wide = pit.as_of("features", day)
        if wide is None or wide.empty:
            continue
        wide = wide.copy()
        wide["as_of"] = pd.Timestamp(day)
        parts.append(wide)
    if not parts:
        return pd.DataFrame()
    long = pd.concat(parts)
    long.index.name = "symbol"
    return long.set_index("as_of", append=True).reorder_levels(
        ["as_of", "symbol"]).sort_index()


def reconstruct_features(bars: Mapping[str, pd.DataFrame],
                         dates: Iterable, *,
                         benchmark_close: pd.Series | None = None,
                         sector_by_symbol: Mapping[str, str] | None = None,
                         sector_etf_close: Mapping[str, pd.Series] | None = None,
                         ) -> pd.DataFrame:
    """Bar-derived features recomputed as-of each historical date, from
    bars truncated to that date (the engines are proven causal; the
    truncation here is what this module must get right — tested)."""
    engines = bar_derived_engines()
    parts = []
    for raw in dates:
        as_of = pd.Timestamp(raw)
        cut = _truncate_bars(bars, as_of)
        if not cut:
            continue
        etf_cut = None
        if sector_etf_close:
            etf_cut = {k: s for k, s in
                       ((k, _truncate_series(v, as_of))
                        for k, v in sector_etf_close.items()) if s is not None}
        ctx = SweepContext(as_of=as_of,
                           benchmark_close=_truncate_series(benchmark_close,
                                                            as_of),
                           sector_by_symbol=sector_by_symbol,
                           sector_etf_close=etf_cut)
        joined: pd.DataFrame | None = None
        for engine in engines:
            result = engine.compute(ctx, cut).df
            joined = result if joined is None else joined.join(result, how="outer")
        if joined is None or joined.empty:
            continue
        joined["as_of"] = as_of
        parts.append(joined)
    if not parts:
        return pd.DataFrame()
    long = pd.concat(parts)
    long.index.name = "symbol"
    return long.set_index("as_of", append=True).reorder_levels(
        ["as_of", "symbol"]).sort_index()


def _pillar_coverage(frame: pd.DataFrame,
                     feature_columns: Iterable[str]) -> dict[str, float]:
    specs = feature_registry.all_specs()
    by_pillar: dict[str, list[str]] = {}
    for column in feature_columns:
        spec = specs.get(column)
        if spec is not None:
            by_pillar.setdefault(spec.pillar.value, []).append(column)
    return {pillar: round(float(frame[cols].notna().any(axis=1).mean()), 4)
            for pillar, cols in sorted(by_pillar.items())}


def build_dataset(pit: PointInTimeStore | None,
                  bars: Mapping[str, pd.DataFrame],
                  bench_open: pd.Series, *,
                  horizon_bars: int = DEFAULT_HORIZON_BARS,
                  bins: int = DEFAULT_BINS,
                  reconstruct_dates: Iterable | None = None,
                  benchmark_close: pd.Series | None = None,
                  sector_by_symbol: Mapping[str, str] | None = None,
                  sector_etf_close: Mapping[str, pd.Series] | None = None,
                  ) -> MLDataset:
    """The full pipeline: PIT features + flagged reconstruction + t+1-open
    excess labels + per-date quantile bins. Unlabelable rows (the recent
    tail) are dropped and COUNTED — never guessed."""
    pit_feats = features_from_pit(pit) if pit is not None else pd.DataFrame()
    pit_dates = (set(pit_feats.index.get_level_values("as_of").unique())
                 if not pit_feats.empty else set())

    rec_feats = pd.DataFrame()
    if reconstruct_dates is not None:
        todo = [pd.Timestamp(d) for d in reconstruct_dates
                if pd.Timestamp(d) not in pit_dates]   # the real thing wins
        rec_feats = reconstruct_features(
            bars, todo, benchmark_close=benchmark_close,
            sector_by_symbol=sector_by_symbol,
            sector_etf_close=sector_etf_close)

    if pit_feats.empty and rec_feats.empty:
        raise ValueError("no features: PIT store is empty and no "
                         "reconstruction dates were given")

    pieces = []
    if not pit_feats.empty:
        pieces.append(pit_feats.assign(reconstructed=False))
    if not rec_feats.empty:
        pieces.append(rec_feats.assign(reconstructed=True))
    features = pd.concat(pieces).sort_index()
    feature_columns = tuple(c for c in features.columns
                            if c not in LABEL_COLUMNS)

    all_dates = features.index.get_level_values("as_of").unique()
    excess = forward_excess_returns(bars, bench_open, all_dates,
                                    horizon_bars=horizon_bars)
    label = quantile_bin(excess, bins=bins)

    frame = features.join(excess).join(label)
    n_before = len(frame)
    frame = frame[frame["label_bin"].notna()]
    dropped = n_before - len(frame)

    balance = (frame["label_bin"].value_counts(normalize=True).sort_index()
               if not frame.empty else pd.Series(dtype=float))
    dates_present = (sorted(frame.index.get_level_values("as_of").unique())
                     if not frame.empty else [])
    card = {
        "rows": int(len(frame)),
        "symbols": int(frame.index.get_level_values("symbol").nunique())
        if not frame.empty else 0,
        "features": len(feature_columns),
        "span": ([str(dates_present[0].date()), str(dates_present[-1].date())]
                 if dates_present else None),
        "dates": len(dates_present),
        "horizon_bars": horizon_bars,
        "bins": bins,
        "label_balance": {str(int(k)): round(float(v), 4)
                          for k, v in balance.items()},
        "reconstructed_share": (round(float(frame["reconstructed"].mean()), 4)
                                if not frame.empty else 0.0),
        "dropped_unlabeled": int(dropped),
        "pillar_coverage": _pillar_coverage(frame, feature_columns)
        if not frame.empty else {},
    }
    return MLDataset(frame=frame, feature_columns=feature_columns, card=card)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _load_bars_from_store(bars_root: Path,
                          symbols: list[str] | None) -> dict[str, pd.DataFrame]:
    from app.intel.data.bars import BarStore

    store = BarStore(root=bars_root)
    out: dict[str, pd.DataFrame] = {}
    if symbols:
        for sid, members in store.group_by_shard(sorted(set(symbols))).items():
            shard = store.load_shard(sid)
            for symbol in members:
                frame = shard["bars"].get(symbol)
                if frame is not None and not frame.empty:
                    out[symbol] = frame
        return out
    for sid in range(store.shard_count):
        shard = store.load_shard(sid)
        for symbol, frame in shard["bars"].items():
            if frame is not None and not frame.empty:
                out[symbol] = frame
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    from app.storage import APP_SUPPORT_DIR

    parser = argparse.ArgumentParser(
        prog="python -m app.intel.scoring.ml.dataset",
        description="Build a leakage-safe ML dataset from the PIT store.")
    parser.add_argument("--out", required=True, type=Path,
                        help="output directory (created if needed)")
    parser.add_argument("--pit-root", type=Path,
                        default=APP_SUPPORT_DIR / "intel")
    parser.add_argument("--bars-root", type=Path,
                        default=APP_SUPPORT_DIR / "screener" / "bars")
    parser.add_argument("--symbols", type=str, default="",
                        help="comma-separated subset (default: every "
                             "symbol in the newest PIT partition)")
    parser.add_argument("--benchmark", type=str, default="SPY")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON_BARS)
    parser.add_argument("--bins", type=int, default=DEFAULT_BINS)
    parser.add_argument("--reconstruct-days", type=int, default=0,
                        help="ALSO reconstruct bar-derived features for the "
                             "last N business days on the benchmark calendar")
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--embargo", type=int, default=None,
                        help="embargo bars (default = horizon)")
    args = parser.parse_args(argv)

    pit = PointInTimeStore(args.pit_root)
    pit_days = pit.dates("features")

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not symbols and pit_days:
        newest = pit.as_of("features", pit_days[-1])
        symbols = list(newest.index) if newest is not None else []

    universe = _load_bars_from_store(args.bars_root,
                                     symbols + [args.benchmark]
                                     if symbols else None)
    bench_bars = universe.pop(args.benchmark, None)
    if bench_bars is None or "Open" not in bench_bars:
        parser.error(f"benchmark {args.benchmark} has no cached bars "
                     f"under {args.bars_root} — cache it first")
    if not universe:
        parser.error("no symbol bars found — run a universe scan first")

    reconstruct_dates = None
    if args.reconstruct_days > 0:
        calendar = bench_bars.index
        calendar = (calendar.tz_localize(None) if calendar.tz is not None
                    else calendar)
        reconstruct_dates = list(calendar[-args.reconstruct_days:])

    dataset = build_dataset(
        pit, universe, bench_bars["Open"],
        horizon_bars=args.horizon, bins=args.bins,
        reconstruct_dates=reconstruct_dates,
        benchmark_close=bench_bars["Close"])

    labeled_dates = dataset.frame.index.get_level_values("as_of").unique()
    splits = purged_walk_forward(labeled_dates, n_splits=args.splits,
                                 horizon_bars=args.horizon,
                                 embargo_bars=args.embargo)
    leaks = embargo_violations(splits, labeled_dates,
                               horizon_bars=args.horizon)
    if leaks:  # pragma: no cover — purged_walk_forward guarantees clean
        raise AssertionError(f"leak detector fired on our own splits: {leaks[:3]}")

    last = splits[-1]
    frame = dataset.frame
    train = frame.loc[frame.index.get_level_values("as_of").isin(last.train_dates)]
    val = frame.loc[frame.index.get_level_values("as_of").isin(last.val_dates)]

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_dir / "dataset.parquet")
    train.to_parquet(out_dir / "train.parquet")
    val.to_parquet(out_dir / "val.parquet")
    card = dict(dataset.card,
                splits=split_dates_summary(splits),
                leak_check="clean",
                train_rows=int(len(train)), val_rows=int(len(val)))
    (out_dir / "data_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
