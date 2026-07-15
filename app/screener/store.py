"""On-disk caches for the screener, under app support (survives restarts).

Three caches:
  * bars    -- per-symbol daily OHLCV tails in 32 hash shards. As of platform
               Milestone 2 this delegates to app.intel.data.bars.BarStore:
               same shard scheme and freshness semantics, Parquet on disk
               (legacy pickle shards are read lazily and retired on the next
               save, so one full scan completes the migration).
  * snapshot -- the finished metrics table (one wide DataFrame), so the tab
               has data the instant it opens.
  * profiles -- company fundamentals per symbol with fetch timestamps, filled
               incrementally by the enrichment worker and merged into the
               snapshot on load.

The module-level function API is unchanged — scanner and tabs are untouched.
"""

import logging
import pickle
import time
from pathlib import Path

import pandas as pd

from app.intel.data.bars import BARS_TAIL_ROWS, N_SHARDS, BarStore
from app.storage import APP_SUPPORT_DIR

log = logging.getLogger(__name__)

SCREENER_DIR = APP_SUPPORT_DIR / "screener"
BARS_DIR = SCREENER_DIR / "bars"
SNAPSHOT_FILE = SCREENER_DIR / "snapshot.pkl"
PROFILES_FILE = SCREENER_DIR / "profiles.pkl"

PROFILE_TTL_SECONDS = 3 * 86400

_bar_store = BarStore(root=BARS_DIR, shard_count=N_SHARDS, tail_rows=BARS_TAIL_ROWS)


# ---- bars shards (delegated) -------------------------------------------------

def shard_id(symbol: str) -> int:
    return _bar_store.shard_id(symbol)


def group_by_shard(symbols: list[str]) -> dict[int, list[str]]:
    return _bar_store.group_by_shard(symbols)


def load_shard(sid: int) -> dict:
    """{"bars": {symbol: DataFrame}, "fetched_at": {symbol: unix_ts}}"""
    return _bar_store.load_shard(sid)


def save_shard(sid: int, shard: dict) -> None:
    _bar_store.save_shard(sid, shard)


def merge_bars(cached: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
    """Append newly downloaded bars onto a cached tail, newest rows winning on
    date collisions (today's partial bar gets replaced by later fetches)."""
    return _bar_store.merge_bars(cached, fresh)


# ---- pickle helpers (snapshot/profiles still use them) -------------------------

def _atomic_pickle(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _safe_unpickle(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        log.exception("Corrupt cache file %s; ignoring", path)
        return None


# ---- snapshot ---------------------------------------------------------------

def save_snapshot(df: pd.DataFrame) -> None:
    _atomic_pickle(SNAPSHOT_FILE, {"saved_at": time.time(), "table": df})


def load_snapshot() -> tuple[pd.DataFrame | None, float]:
    payload = _safe_unpickle(SNAPSHOT_FILE)
    if isinstance(payload, dict) and isinstance(payload.get("table"), pd.DataFrame):
        return payload["table"], payload.get("saved_at", 0.0)
    return None, 0.0


# ---- profiles ---------------------------------------------------------------

def load_profiles() -> dict:
    """{symbol: {"data": {...} | None, "fetched_at": unix_ts}}"""
    payload = _safe_unpickle(PROFILES_FILE)
    return payload if isinstance(payload, dict) else {}


def save_profiles(profiles: dict) -> None:
    _atomic_pickle(PROFILES_FILE, profiles)


def profile_is_fresh(entry: dict | None) -> bool:
    if not entry:
        return False
    age = time.time() - entry.get("fetched_at", 0)
    if entry.get("data") is None:
        # Failed fetches retry sooner than successful ones expire.
        return age < 6 * 3600
    return age < PROFILE_TTL_SECONDS


def clear_all() -> None:
    """Wipe every screener cache (troubleshooting hook)."""
    _bar_store.clear()
    for path in [SNAPSHOT_FILE, PROFILES_FILE]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.exception("Couldn't delete %s", path)
