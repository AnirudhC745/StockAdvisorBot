"""Scan orchestration: universe -> bars -> indicators -> snapshot table.

The scan streams the universe shard-by-shard (32 hash shards, ~175 symbols
each): load the shard's cached bars, batch-download only what's missing or
stale, recompute indicator snapshots, persist the shard, move on. Memory stays
flat, a warm cache turns a rescan into a few small delta downloads, and
progress/cancel callbacks keep the UI honest.

Company profiles are deliberately NOT part of the scan -- per-symbol profile
fetches are slow, so enrich_profiles() runs as its own background pass that
tops up the snapshot incrementally.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

from app.screener import indicators, store
from app.screener.providers import PROFILE_FIELDS, DataProvider, get_provider
from app.screener.universe import load_universe

log = logging.getLogger(__name__)

BENCHMARK = "SPY"

#: bars newer than this are trusted without re-downloading (intraday refresh
#: cadence; a manual Rescan bypasses nothing -- it just re-runs and tops up).
FRESH_SECONDS = 15 * 60

#: identity + computed columns come first; profile columns merge in after.
IDENTITY_COLUMNS = ["symbol", "name", "exchange"]


class ScanCancelled(Exception):
    pass


def _check_cancel(cancel_cb):
    if cancel_cb is not None and cancel_cb():
        raise ScanCancelled()


def _notify(progress_cb, done: int, total: int, message: str):
    if progress_cb is not None:
        progress_cb(done, total, message)


def _stale_split(symbols: list[str], shard: dict,
                 fresh_seconds: float = FRESH_SECONDS) -> tuple[list[str], list[str]]:
    """Partition into (needs_full_download, needs_topup). Fresh symbols are in
    neither list. Cached-but-old symbols with a small gap only fetch the gap.

    `fresh_seconds` is the trust window: bars fetched more recently than this
    are reused as-is. A live (intraday) refresh passes a short window so the
    targeted symbols actually re-download; the default full scan keeps the
    15-minute cadence."""
    now = time.time()
    full, topup = [], []
    for symbol in symbols:
        bars = shard["bars"].get(symbol)
        if bars is None or bars.empty or len(bars) < 30:
            full.append(symbol)
            continue
        if now - shard["fetched_at"].get(symbol, 0) < fresh_seconds:
            continue
        gap_days = (datetime.now() - bars.index[-1].to_pydatetime().replace(tzinfo=None)).days
        if gap_days > 25:
            full.append(symbol)
        else:
            topup.append(symbol)
    return full, topup


def _download_shard(provider: DataProvider, shard: dict, full: list[str], topup: list[str]):
    now = time.time()
    if topup:
        fresh = provider.fetch_history(topup, period="1mo")
        for symbol, bars in fresh.items():
            shard["bars"][symbol] = store.merge_bars(shard["bars"].get(symbol), bars)
            shard["fetched_at"][symbol] = now
    if full:
        fresh = provider.fetch_history(full)
        for symbol, bars in fresh.items():
            shard["bars"][symbol] = bars
            shard["fetched_at"][symbol] = now


def _benchmark_close(provider: DataProvider) -> pd.Series | None:
    sid = store.shard_id(BENCHMARK)
    shard = store.load_shard(sid)
    full, topup = _stale_split([BENCHMARK], shard)
    if full or topup:
        _download_shard(provider, shard, full, topup)
        store.save_shard(sid, shard)
    bars = shard["bars"].get(BENCHMARK)
    return bars["Close"] if bars is not None and not bars.empty else None


def scan(
    symbols: list[dict] | None = None,
    provider: DataProvider | None = None,
    progress_cb=None,
    cancel_cb=None,
    fresh_seconds: float = FRESH_SECONDS,
    persist: bool = True,
) -> pd.DataFrame:
    """Run a full scan and return the snapshot DataFrame.

    symbols: [{symbol, name, exchange}, ...]; defaults to the whole universe.
    progress_cb(done, total, message) fires per shard; cancel_cb() -> True
    aborts with ScanCancelled (already-scanned shards stay cached, so the next
    scan resumes cheaply).
    fresh_seconds: cache trust window (see _stale_split). A live refresh of a
    targeted symbol subset passes a short window to force fresh bars.
    persist: when False (targeted live refresh), the returned table is NOT
    saved over the full snapshot on disk — only the shard bar caches update.
    """
    provider = provider or get_provider()
    if symbols is None:
        _notify(progress_cb, 0, 1, "Loading ticker universe…")
        symbols = load_universe()
    identity = {row["symbol"]: row for row in symbols}

    _notify(progress_cb, 0, 1, "Fetching benchmark (SPY)…")
    bench_close = _benchmark_close(provider)

    groups = store.group_by_shard(list(identity))
    total = len(identity)
    done = 0
    rows = []
    started = time.time()

    for sid in sorted(groups):
        _check_cancel(cancel_cb)
        shard_symbols = groups[sid]
        shard = store.load_shard(sid)

        full, topup = _stale_split(shard_symbols, shard, fresh_seconds)
        if full or topup:
            _download_shard(provider, shard, full, topup)
            store.save_shard(sid, shard)

        for symbol in shard_symbols:
            bars = shard["bars"].get(symbol)
            if bars is None or bars.empty:
                continue  # unfetchable (delisted, no Yahoo data) -> skip row
            try:
                metrics = indicators.snapshot(bars, benchmark_close=bench_close)
            except Exception:
                log.exception("Indicator computation failed for %s", symbol)
                continue
            metrics.update(identity[symbol])
            rows.append(metrics)

        done += len(shard_symbols)
        elapsed = time.time() - started
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        _notify(progress_cb, done, total,
                f"Scanned {done:,}/{total:,} — ETA {eta/60:.0f}m {eta % 60:.0f}s")

    table = pd.DataFrame(rows)
    if not table.empty:
        ordered = IDENTITY_COLUMNS + [c for c in table.columns if c not in IDENTITY_COLUMNS]
        table = table[ordered].reset_index(drop=True)
        table["last_updated"] = time.time()
        table = merge_profiles(table, store.load_profiles())
        if persist:
            store.save_snapshot(table)
    return table


def load_cached_snapshot() -> tuple[pd.DataFrame | None, float]:
    """Last finished scan (already profile-merged), for instant tab startup."""
    return store.load_snapshot()


def stream_universe_bars(
    symbols: list[dict] | None = None,
    provider: DataProvider | None = None,
    fresh_seconds: float = FRESH_SECONDS,
    progress_cb=None,
    cancel_cb=None,
):
    """Yield (identity_row, bars_df) for each universe symbol, one shard at a
    time, refreshing stale bars as it goes (same cache + freshness rules as
    scan()). Memory stays flat — a shard's worth at a time — and the caller
    decides what to compute per symbol.

    This is the lightweight cousin of scan(): it does NOT build the indicator
    snapshot or persist a snapshot.pkl, so the poller can run a market-wide
    strategy sweep off the already-cached bars without the full screener cost.
    """
    provider = provider or get_provider()
    if symbols is None:
        symbols = load_universe()
    identity = {row["symbol"]: row for row in symbols}
    groups = store.group_by_shard(list(identity))
    total = len(identity)
    done = 0

    for sid in sorted(groups):
        _check_cancel(cancel_cb)
        shard_symbols = groups[sid]
        shard = store.load_shard(sid)

        full, topup = _stale_split(shard_symbols, shard, fresh_seconds)
        if full or topup:
            _download_shard(provider, shard, full, topup)
            store.save_shard(sid, shard)

        for symbol in shard_symbols:
            bars = shard["bars"].get(symbol)
            if bars is not None and not bars.empty:
                yield identity[symbol], bars

        done += len(shard_symbols)
        _notify(progress_cb, done, total, f"Market scan {done:,}/{total:,}")


# ---- profile enrichment ------------------------------------------------------

def merge_profiles(table: pd.DataFrame, profiles: dict) -> pd.DataFrame:
    """Attach profile columns to the snapshot; symbols without a cached
    profile stay NaN (rendered N/A, never fabricated)."""
    if table.empty:
        return table
    data = {field: [] for field in PROFILE_FIELDS}
    for symbol in table["symbol"]:
        entry = profiles.get(symbol) or {}
        payload = entry.get("data") or {}
        for field in PROFILE_FIELDS:
            data[field].append(payload.get(field))
    for field in PROFILE_FIELDS:
        table[field] = data[field]
    return table


def enrich_profiles(
    symbols: list[str],
    provider: DataProvider | None = None,
    progress_cb=None,
    cancel_cb=None,
    max_workers: int = 12,
    save_every: int = 50,
) -> dict:
    """Fetch company profiles for `symbols` that aren't freshly cached.

    Runs in the caller's (background) thread with an internal worker pool.
    Persists the cache as it goes so an aborted run keeps its progress.
    Returns the full profile cache when done.
    """
    provider = provider or get_provider()
    profiles = store.load_profiles()
    todo = [s for s in symbols if not store.profile_is_fresh(profiles.get(s))]
    if not todo:
        return profiles

    done = 0
    since_save = 0
    failed: list[str] = []
    cancelled = False
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(provider.fetch_profile, s): s for s in todo}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                data = future.result()
            except Exception:
                data = None
            if data is None:
                failed.append(symbol)
            profiles[symbol] = {"data": data, "fetched_at": time.time()}
            done += 1
            since_save += 1
            if since_save >= save_every:
                store.save_profiles(profiles)
                since_save = 0
            _notify(progress_cb, done, len(todo), f"Company data {done:,}/{len(todo):,}")
            if cancel_cb is not None and cancel_cb():
                for f in futures:
                    f.cancel()
                cancelled = True
                break

    # Concurrent fetches occasionally trip Yahoo's crumb/auth checks; one
    # serial second pass recovers most of those cheaply.
    if failed and not cancelled:
        for i, symbol in enumerate(failed, 1):
            if cancel_cb is not None and cancel_cb():
                break
            data = provider.fetch_profile(symbol)
            if data is not None:
                profiles[symbol] = {"data": data, "fetched_at": time.time()}
            _notify(progress_cb, len(todo), len(todo),
                    f"Company data — retrying failed ({i}/{len(failed)})")
    store.save_profiles(profiles)
    return profiles
