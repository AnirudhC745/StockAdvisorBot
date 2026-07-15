"""PointInTimeStore — the append-only feature/score archive (ARCHITECTURE D4).

Layout:  root/<dataset>/as_of=YYYY-MM-DD/<key>.parquet

Every sweep appends that day's snapshots; history is NEVER overwritten —
re-running a sweep the same day replaces only that day's partition
(idempotent by day, immutable across days). ML training and backtests read
via as-of joins, which is what makes them honest; it also means survivorship
bias heals itself for every date after this store ships, because delisted
symbols stay in their historical partitions forever.

Frames are stored via pandas' parquet round-trip (symbol index preserved).
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import shutil
from pathlib import Path

import pandas as pd

from app.intel.core.errors import StoreError

log = logging.getLogger(__name__)

_PARTITION_RE = re.compile(r"^as_of=(\d{4}-\d{2}-\d{2})$")


def _coerce_date(value: dt.date | dt.datetime | str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


class PointInTimeStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _partition(self, dataset: str, as_of: dt.date) -> Path:
        return self.root / dataset / f"as_of={as_of.isoformat()}"

    # ---- write -----------------------------------------------------------------

    def append(self, frame: pd.DataFrame, *, dataset: str, as_of, key: str) -> Path:
        """Write one engine's snapshot for one day. Re-appending the same
        (dataset, as_of, key) overwrites just that file — never other days."""
        if not key or "/" in key:
            raise StoreError(f"invalid PIT key {key!r}")
        as_of = _coerce_date(as_of)
        partition = self._partition(dataset, as_of)
        partition.mkdir(parents=True, exist_ok=True)
        path = partition / f"{key}.parquet"
        tmp = path.with_suffix(".tmp")
        frame.to_parquet(tmp)
        tmp.replace(path)
        return path

    # ---- read ------------------------------------------------------------------

    def dates(self, dataset: str) -> list[dt.date]:
        base = self.root / dataset
        if not base.exists():
            return []
        found = []
        for child in base.iterdir():
            match = _PARTITION_RE.match(child.name)
            if match and child.is_dir():
                found.append(dt.date.fromisoformat(match.group(1)))
        return sorted(found)

    def as_of(self, dataset: str, when, key: str | None = None) -> pd.DataFrame | None:
        """The most recent snapshot at-or-before `when` (the as-of join).
        key=None joins every key in the winning partition on the index
        (outer), prefixing nothing — engines own disjoint column names."""
        when = _coerce_date(when)
        eligible = [d for d in self.dates(dataset) if d <= when]
        if not eligible:
            return None
        partition = self._partition(dataset, max(eligible))
        files = sorted(partition.glob("*.parquet"))
        if key is not None:
            path = partition / f"{key}.parquet"
            return pd.read_parquet(path) if path.exists() else None
        if not files:
            return None
        joined: pd.DataFrame | None = None
        for file in files:
            frame = pd.read_parquet(file)
            joined = frame if joined is None else joined.join(frame, how="outer")
        return joined

    def history(self, dataset: str, key: str, start=None, end=None) -> pd.DataFrame:
        """Long frame of every partition of `key` in [start, end], with an
        `as_of` column — the ML training feed."""
        start = _coerce_date(start) if start is not None else dt.date.min
        end = _coerce_date(end) if end is not None else dt.date.max
        parts = []
        for day in self.dates(dataset):
            if not (start <= day <= end):
                continue
            path = self._partition(dataset, day) / f"{key}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path)
            frame = frame.assign(as_of=pd.Timestamp(day))
            parts.append(frame)
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts)

    # ---- retention ----------------------------------------------------------------

    def retention(self, dataset: str, keep_days: int, today=None) -> int:
        """Prune partitions older than `today - keep_days`. Returns the
        number removed. Default policy is keep-everything; this exists so a
        policy CAN be applied deliberately, never accidentally."""
        today = _coerce_date(today) if today is not None else dt.date.today()
        cutoff = today - dt.timedelta(days=keep_days)
        removed = 0
        for day in self.dates(dataset):
            if day < cutoff:
                shutil.rmtree(self._partition(dataset, day), ignore_errors=True)
                removed += 1
        return removed
