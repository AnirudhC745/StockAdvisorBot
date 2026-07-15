"""Milestone 2 acceptance gate: the screener scan must produce an IDENTICAL
snapshot on the same cached bars across all three storage paths —

  1. legacy pickle shards (pre-migration read path)
  2. parquet shards (post-migration read path)
  3. cold start (empty store, bars fetched via the provider)

— with zero provider calls on a warm cache. All synthetic, no network."""

import pickle
import time

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.data.bars import BarStore
from app.screener import scanner, store


def recent_bars(n=300, seed=0):
    """Synthetic OHLCV ending 'now', so the freshness gap check stays quiet."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now().normalize(), periods=n, freq="B", name="Date")
    close = 100 + 10 * np.sin(np.arange(n) / 15) + rng.normal(0, 0.5, n).cumsum() * 0.2
    return pd.DataFrame(
        {"Open": close - 0.2, "High": close + 0.8, "Low": close - 0.8,
         "Close": close, "Volume": (1e6 + rng.integers(0, 5e5, n)).astype(float)},
        index=idx)


SYMBOLS = [f"EQ{i:03d}" for i in range(40)] + ["SPY"]
UNIVERSE = [{"symbol": s, "name": f"Equity {s}", "exchange": "NASDAQ"}
            for s in SYMBOLS if s != "SPY"]
BANK = {s: recent_bars(seed=i) for i, s in enumerate(SYMBOLS)}


class FakeProvider:
    def __init__(self):
        self.calls = 0

    def fetch_history(self, symbols, period="2y"):
        self.calls += 1
        return {s: BANK[s].copy() for s in symbols if s in BANK}

    def fetch_profile(self, symbol):
        return None


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point the whole store module at a temp sandbox."""
    bars_dir = tmp_path / "bars"
    monkeypatch.setattr(store, "_bar_store", BarStore(root=bars_dir))
    monkeypatch.setattr(store, "SNAPSHOT_FILE", tmp_path / "snapshot.pkl")
    monkeypatch.setattr(store, "PROFILES_FILE", tmp_path / "profiles.pkl")
    return bars_dir


def seed_legacy_pickles(bars_dir):
    """Write every symbol's bars as LEGACY pickle shards, freshly fetched."""
    now = time.time()
    groups = store.group_by_shard(SYMBOLS)
    bars_dir.mkdir(parents=True, exist_ok=True)
    for sid, members in groups.items():
        shard = {"bars": {s: BANK[s].copy() for s in members},
                 "fetched_at": {s: now for s in members}}
        with open(bars_dir / f"bars_{sid:02d}.pkl", "wb") as fh:
            pickle.dump(shard, fh, protocol=pickle.HIGHEST_PROTOCOL)


def run_scan(provider):
    table = scanner.scan(symbols=UNIVERSE, provider=provider, persist=False)
    assert not table.empty
    return table.drop(columns=["last_updated"])


def test_snapshot_identical_across_pickle_parquet_and_cold_start(sandbox):
    bars_dir = sandbox

    # --- run 1: warm legacy pickles ------------------------------------------
    seed_legacy_pickles(bars_dir)
    warm_provider = FakeProvider()
    table_pickle = run_scan(warm_provider)
    assert warm_provider.calls == 0, "warm cache must not touch the provider"

    # --- migrate: load + save every shard -> parquet, pickles retired ---------
    for sid in store.group_by_shard(SYMBOLS):
        store.save_shard(sid, store.load_shard(sid))
    assert not list(bars_dir.glob("*.pkl")), "migration must retire pickles"
    assert list(bars_dir.glob("*.parquet")), "migration must write parquet"

    # --- run 2: warm parquet ---------------------------------------------------
    parquet_provider = FakeProvider()
    table_parquet = run_scan(parquet_provider)
    assert parquet_provider.calls == 0
    assert_frame_equal(table_pickle, table_parquet)

    # --- run 3: cold start in a fresh directory --------------------------------
    store._bar_store.root = bars_dir.parent / "bars_cold"
    cold_provider = FakeProvider()
    table_cold = run_scan(cold_provider)
    assert cold_provider.calls > 0, "cold start must fetch"
    assert list(store._bar_store.root.glob("*.parquet")), \
        "cold start must write parquet directly (no pickle era)"
    assert_frame_equal(table_pickle, table_cold)


def test_streamer_serves_from_migrated_store(sandbox):
    """stream_universe_bars (the poller's market-wide sweep) must work
    unchanged through the migrated store."""
    seed_legacy_pickles(sandbox)
    provider = FakeProvider()
    seen = {row["symbol"]: bars
            for row, bars in scanner.stream_universe_bars(
                symbols=UNIVERSE, provider=provider)}
    assert len(seen) == len(UNIVERSE)
    assert provider.calls == 0                       # fresh cache -> no fetches
    assert_frame_equal(seen["EQ000"], BANK["EQ000"], check_freq=False)


@pytest.mark.perf
def test_parquet_shard_load_speed(sandbox):
    """Wall-time guard: one ~175-symbol parquet shard must load fast enough
    that a 32-shard pass stays within the same order as the pickle baseline."""
    big = {"bars": {f"S{i:04d}": recent_bars(560, seed=i) for i in range(175)},
           "fetched_at": {f"S{i:04d}": time.time() for i in range(175)}}
    store.save_shard(0, big)

    start = time.perf_counter()
    loaded = store.load_shard(0)
    elapsed = time.perf_counter() - start
    assert len(loaded["bars"]) == 175
    assert elapsed < 1.0, f"parquet shard load took {elapsed:.3f}s"
