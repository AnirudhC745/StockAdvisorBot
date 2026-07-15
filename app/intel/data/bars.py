"""BarStore — sharded OHLCV cache, Parquet-backed (ARCHITECTURE.md D7).

Preserves the screener's proven semantics exactly — 32 crc32 hash shards,
per-symbol fetched_at trust windows, gap-only top-ups, tail truncation —
behind a class with an explicit root (DI-friendly, trivially testable).

Storage format: one Parquet file per shard holding every symbol's bars in
long form (__symbol__ + __ts_ns__ columns), with per-symbol metadata
(fetched_at, exact column order, index name, timezone) in the Parquet schema
metadata — one self-contained file per shard, no sidecars. Timestamps are
stored as UTC int64 nanoseconds plus the original tz string, which
round-trips tz-aware AND tz-naive indexes exactly.

Migration from the legacy pickle shards is lazy: load reads the pickle when
no Parquet exists yet; save always writes Parquet (atomically) and then
removes the pickle. One full scan therefore completes the migration.

FreshnessPolicy is the extracted _stale_split logic the scanner now
delegates to — same thresholds, clock-injectable.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import pickle
import zlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

N_SHARDS = 32
BARS_TAIL_ROWS = 560           # ~2y of daily bars, aligned with HISTORY_PERIOD
_META_KEY = b"stonks_bar_meta"
_SYM, _TS = "__symbol__", "__ts_ns__"


# --------------------------------------------------------------------------
# Freshness policy (extracted scanner._stale_split, semantics identical)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class FreshnessPolicy:
    """Partitions symbols into (needs_full_download, needs_topup); symbols
    with bars fresher than `fresh_seconds` are in neither list. Cached-but-
    old symbols with a small calendar gap only fetch the gap; a gap beyond
    `max_gap_days` (or a thin cache) warrants a full re-download."""

    fresh_seconds: float = 900.0
    min_rows: int = 30
    max_gap_days: int = 25

    def split(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        fetched_at: dict[str, float],
        now_epoch: float,
        now_local: dt.datetime,
    ) -> tuple[list[str], list[str]]:
        full, topup = [], []
        for symbol in symbols:
            frame = bars.get(symbol)
            if frame is None or frame.empty or len(frame) < self.min_rows:
                full.append(symbol)
                continue
            if now_epoch - fetched_at.get(symbol, 0) < self.fresh_seconds:
                continue
            last = frame.index[-1].to_pydatetime().replace(tzinfo=None)
            gap_days = (now_local - last).days
            (full if gap_days > self.max_gap_days else topup).append(symbol)
        return full, topup


# --------------------------------------------------------------------------
# BarStore
# --------------------------------------------------------------------------

class BarStore:
    def __init__(self, root: Path, shard_count: int = N_SHARDS,
                 tail_rows: int = BARS_TAIL_ROWS):
        self.root = Path(root)
        self.shard_count = shard_count
        self.tail_rows = tail_rows

    # ---- sharding ---------------------------------------------------------------

    def shard_id(self, symbol: str) -> int:
        return zlib.crc32(symbol.encode()) % self.shard_count

    def group_by_shard(self, symbols: list[str]) -> dict[int, list[str]]:
        groups: dict[int, list[str]] = {}
        for symbol in symbols:
            groups.setdefault(self.shard_id(symbol), []).append(symbol)
        return groups

    def _parquet_path(self, sid: int) -> Path:
        return self.root / f"bars_{sid:02d}.parquet"

    def _pickle_path(self, sid: int) -> Path:
        return self.root / f"bars_{sid:02d}.pkl"

    # ---- load ---------------------------------------------------------------------

    def load_shard(self, sid: int) -> dict:
        """{"bars": {symbol: DataFrame}, "fetched_at": {symbol: unix_ts}} —
        the exact legacy shape, so scanner logic is unchanged."""
        parquet = self._parquet_path(sid)
        if parquet.exists():
            try:
                return self._read_parquet_shard(parquet)
            except Exception:
                log.exception("Corrupt parquet shard %s; falling back", parquet)
        payload = self._safe_unpickle(self._pickle_path(sid))
        if isinstance(payload, dict) and "bars" in payload:
            return payload
        return {"bars": {}, "fetched_at": {}}

    @staticmethod
    def _safe_unpickle(path: Path):
        if not path.exists():
            return None
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except Exception:
            log.exception("Corrupt cache file %s; ignoring", path)
            return None

    def _read_parquet_shard(self, path: Path) -> dict:
        table = pq.read_table(path)
        meta_raw = (table.schema.metadata or {}).get(_META_KEY)
        meta = json.loads(meta_raw.decode()) if meta_raw else {}
        long_df = table.to_pandas()

        bars: dict[str, pd.DataFrame] = {}
        if not long_df.empty:
            for symbol, group in long_df.groupby(_SYM, sort=False):
                sym_meta = meta.get("symbols", {}).get(symbol, {})
                tz = sym_meta.get("tz")
                unit = sym_meta.get("unit", "ns")
                # _TS is int64 UTC *nanoseconds* (normalized on save); restore
                # the original resolution + tz so round-trips are exact.
                index = pd.DatetimeIndex(
                    group[_TS].to_numpy().view("datetime64[ns]")).as_unit(unit)
                if tz:
                    index = index.tz_localize("UTC").tz_convert(tz)
                index.name = sym_meta.get("index_name")
                columns = sym_meta.get("columns") or [
                    c for c in group.columns if c not in (_SYM, _TS)]
                frame = group[columns].copy()
                frame.index = index
                bars[symbol] = frame
        fetched_at = {s: m.get("fetched_at", 0.0)
                      for s, m in meta.get("symbols", {}).items() if s in bars}
        return {"bars": bars, "fetched_at": fetched_at}

    # ---- save ---------------------------------------------------------------------

    def save_shard(self, sid: int, shard: dict) -> None:
        # Keep only the tail each symbol's indicators actually need
        # (mutates shard["bars"] like the legacy store did — callers rely
        # on the trimmed frames staying attached to the shard dict).
        shard["bars"] = {
            sym: df.iloc[-self.tail_rows:] for sym, df in shard["bars"].items()
        }
        parts: list[pd.DataFrame] = []
        meta: dict = {"symbols": {}}
        for symbol, df in shard["bars"].items():
            index = df.index
            tz = str(index.tz) if getattr(index, "tz", None) is not None else None
            unit = getattr(index, "unit", "ns")   # pandas >= 2 carries s/ms/us/ns
            # Normalize to UTC nanoseconds for storage regardless of the
            # index's native resolution — .asi8 alone is unit-dependent.
            ts_utc = index.tz_convert("UTC").tz_localize(None) if tz else index
            ts_ns = ts_utc.as_unit("ns").asi8
            part = df.reset_index(drop=True)
            part[_SYM] = symbol
            part[_TS] = ts_ns
            parts.append(part)
            meta["symbols"][symbol] = {
                "fetched_at": float(shard.get("fetched_at", {}).get(symbol, 0.0)),
                "columns": [str(c) for c in df.columns],
                "index_name": index.name,
                "tz": tz,
                "unit": unit,
            }

        if parts:
            long_df = pd.concat(parts, ignore_index=True)
        else:
            long_df = pd.DataFrame({_SYM: pd.Series(dtype=str),
                                    _TS: pd.Series(dtype="int64")})

        table = pa.Table.from_pandas(long_df, preserve_index=False)
        table = table.replace_schema_metadata(
            {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta).encode()})

        path = self._parquet_path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.replace(path)

        # Parquet is now the source of truth for this shard — retire the pickle.
        self._pickle_path(sid).unlink(missing_ok=True)

    # ---- merge ---------------------------------------------------------------------

    def merge_bars(self, cached: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
        """Append newly downloaded bars onto a cached tail, newest rows
        winning on date collisions (today's partial bar gets replaced by
        later fetches)."""
        if cached is None or cached.empty:
            return fresh
        merged = pd.concat([cached, fresh])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        return merged.iloc[-self.tail_rows:]

    # ---- maintenance ----------------------------------------------------------------

    def clear(self) -> None:
        for pattern in ("bars_*.parquet", "bars_*.pkl"):
            for path in self.root.glob(pattern):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    log.exception("Couldn't delete %s", path)
