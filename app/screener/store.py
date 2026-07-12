"""On-disk caches for the screener, under app support (survives restarts).

Three caches:
  * bars    -- per-symbol daily OHLCV tails, pickled in 32 hash shards so a
               scan streams shard-by-shard instead of holding the whole
               universe's history in memory.
  * snapshot -- the finished metrics table (one wide DataFrame), so the tab
               has data the instant it opens.
  * profiles -- company fundamentals per symbol with fetch timestamps, filled
               incrementally by the enrichment worker and merged into the
               snapshot on load.
"""

import logging
import pickle
import time
import zlib
from pathlib import Path

import pandas as pd

from app.storage import APP_SUPPORT_DIR

log = logging.getLogger(__name__)

SCREENER_DIR = APP_SUPPORT_DIR / "screener"
BARS_DIR = SCREENER_DIR / "bars"
SNAPSHOT_FILE = SCREENER_DIR / "snapshot.pkl"
PROFILES_FILE = SCREENER_DIR / "profiles.pkl"

N_SHARDS = 32
BARS_TAIL_ROWS = 560           # ~2y aligned with providers.HISTORY_PERIOD
PROFILE_TTL_SECONDS = 3 * 86400


def shard_id(symbol: str) -> int:
    return zlib.crc32(symbol.encode()) % N_SHARDS


def group_by_shard(symbols: list[str]) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = {}
    for symbol in symbols:
        groups.setdefault(shard_id(symbol), []).append(symbol)
    return groups


def _shard_path(sid: int) -> Path:
    return BARS_DIR / f"bars_{sid:02d}.pkl"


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


# ---- bars shards -----------------------------------------------------------

def load_shard(sid: int) -> dict:
    """{"bars": {symbol: DataFrame}, "fetched_at": {symbol: unix_ts}}"""
    payload = _safe_unpickle(_shard_path(sid))
    if isinstance(payload, dict) and "bars" in payload:
        return payload
    return {"bars": {}, "fetched_at": {}}


def save_shard(sid: int, shard: dict) -> None:
    # Keep only the tail each symbol's indicators actually need.
    shard["bars"] = {
        sym: df.iloc[-BARS_TAIL_ROWS:] for sym, df in shard["bars"].items()
    }
    _atomic_pickle(_shard_path(sid), shard)


def merge_bars(cached: pd.DataFrame | None, fresh: pd.DataFrame) -> pd.DataFrame:
    """Append newly downloaded bars onto a cached tail, newest rows winning on
    date collisions (today's partial bar gets replaced by later fetches)."""
    if cached is None or cached.empty:
        return fresh
    merged = pd.concat([cached, fresh])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged.iloc[-BARS_TAIL_ROWS:]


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
    for path in [SNAPSHOT_FILE, PROFILES_FILE, *BARS_DIR.glob("bars_*.pkl")]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.exception("Couldn't delete %s", path)
