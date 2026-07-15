"""Caching tier (c) of ARCHITECTURE.md D7: raw provider TTL cache, plus the
bar fingerprint that keys tier (a) memoization.

TTL is decided AT READ TIME (`get(..., ttl_seconds=...)`), not at write time —
the same stored response can be "fresh enough" for a sweep and "too stale"
for a live view, and per-data-class TTLs live in config, not in the cache.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
from pathlib import Path

import pandas as pd

from app.intel.core.clock import Clock, SystemClock

log = logging.getLogger(__name__)


def bars_fingerprint(df: pd.DataFrame | None) -> tuple[str, int, int]:
    """(last_bar_ts_iso, n_rows, content_digest) — changes iff the bars
    changed. This is the ONLY cache-coherence key for computed features
    (D7): if bars changed the fingerprint changed, nothing else invalidates.
    Cheap: frames are tail-truncated (<= ~560 rows)."""
    if df is None or len(df) == 0:
        return ("", 0, 0)
    digest = int(pd.util.hash_pandas_object(df, index=True).sum()) & 0x7FFFFFFFFFFFFFFF
    return (str(df.index[-1]), len(df), digest)


class TTLCache:
    """Two-level (memory + optional disk) cache for raw provider payloads.

    Keys are (namespace, key) — namespace is the data class ("bars",
    "profiles", "news", ...). Disk layout: root/namespace/<sha1(key)>.pkl
    holding {"stored_at": unix_ts, "key": key, "value": payload}. Values are
    OUR OWN fetched payloads, so pickle's code-execution caveat doesn't apply
    to foreign files — the cache dir is app-private.
    """

    def __init__(self, root: Path | None = None, clock: Clock | None = None):
        self._root = root
        self._clock = clock or SystemClock()
        self._memory: dict[tuple[str, str], tuple[float, object]] = {}

    def _now(self) -> float:
        return self._clock.now().timestamp()

    def _path(self, namespace: str, key: str) -> Path | None:
        if self._root is None:
            return None
        digest = hashlib.sha1(key.encode()).hexdigest()
        return self._root / namespace / f"{digest}.pkl"

    def put(self, namespace: str, key: str, value) -> None:
        stored_at = self._now()
        self._memory[(namespace, key)] = (stored_at, value)
        path = self._path(namespace, key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"stored_at": stored_at, "key": key, "value": value}, fh,
                            protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except OSError:
            log.exception("TTLCache disk write failed for %s/%s", namespace, key)

    def get(self, namespace: str, key: str, ttl_seconds: float):
        """The cached value if stored within `ttl_seconds`, else None."""
        entry = self._memory.get((namespace, key))
        if entry is None:
            entry = self._load_disk(namespace, key)
            if entry is not None:
                self._memory[(namespace, key)] = entry
        if entry is None:
            return None
        stored_at, value = entry
        if self._now() - stored_at > ttl_seconds:
            return None
        return value

    def _load_disk(self, namespace: str, key: str):
        path = self._path(namespace, key)
        if path is None or not path.exists():
            return None
        try:
            with open(path, "rb") as fh:
                payload = pickle.load(fh)
            if isinstance(payload, dict) and payload.get("key") == key:
                return (payload["stored_at"], payload["value"])
        except Exception:
            log.exception("TTLCache corrupt entry %s; ignoring", path)
        return None

    def purge(self, namespace: str | None = None) -> None:
        self._memory = {} if namespace is None else {
            k: v for k, v in self._memory.items() if k[0] != namespace}
        if self._root is None:
            return
        dirs = [self._root / namespace] if namespace else \
            [d for d in self._root.iterdir() if d.is_dir()] if self._root.exists() else []
        for directory in dirs:
            if directory.exists():
                for file in directory.glob("*.pkl"):
                    file.unlink(missing_ok=True)
