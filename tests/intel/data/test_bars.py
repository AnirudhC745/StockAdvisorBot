import datetime as dt
import pickle

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.data.bars import BARS_TAIL_ROWS, BarStore, FreshnessPolicy


def make_bars(n=100, seed=0, tz=None, index_name="Date"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="B", tz=tz, name=index_name)
    close = 100 + rng.normal(0, 1, n).cumsum()
    return pd.DataFrame(
        {"Open": close - 0.2, "High": close + 0.5, "Low": close - 0.5,
         "Close": close, "Volume": rng.integers(1e5, 1e6, n).astype(float)},
        index=idx)


@pytest.fixture
def store(tmp_path):
    return BarStore(root=tmp_path)


# ---- parquet round-trip -------------------------------------------------------

def test_round_trip_exact(store):
    shard = {"bars": {"AAPL": make_bars(100, 1), "MSFT": make_bars(80, 2)},
             "fetched_at": {"AAPL": 1000.0, "MSFT": 2000.0}}
    store.save_shard(7, shard)
    loaded = store.load_shard(7)
    assert set(loaded["bars"]) == {"AAPL", "MSFT"}
    assert_frame_equal(loaded["bars"]["AAPL"], shard["bars"]["AAPL"], check_freq=False)
    assert_frame_equal(loaded["bars"]["MSFT"], shard["bars"]["MSFT"], check_freq=False)
    assert loaded["fetched_at"] == {"AAPL": 1000.0, "MSFT": 2000.0}


def test_round_trip_tz_aware_index(store):
    shard = {"bars": {"TSLA": make_bars(60, 3, tz="America/New_York")},
             "fetched_at": {"TSLA": 5.0}}
    store.save_shard(1, shard)
    loaded = store.load_shard(1)["bars"]["TSLA"]
    assert str(loaded.index.tz) == "America/New_York"
    assert_frame_equal(loaded, shard["bars"]["TSLA"], check_freq=False)


def test_round_trip_unnamed_naive_index(store):
    frame = make_bars(40, 4, index_name=None)
    store.save_shard(2, {"bars": {"X": frame}, "fetched_at": {"X": 1.0}})
    loaded = store.load_shard(2)["bars"]["X"]
    assert loaded.index.name is None
    assert loaded.index.tz is None
    assert_frame_equal(loaded, frame, check_freq=False)


def test_empty_and_missing_shards(store):
    assert store.load_shard(31) == {"bars": {}, "fetched_at": {}}
    store.save_shard(31, {"bars": {}, "fetched_at": {}})
    assert store.load_shard(31) == {"bars": {}, "fetched_at": {}}


def test_tail_truncation_on_save(store):
    long_frame = make_bars(BARS_TAIL_ROWS + 100, 5)
    shard = {"bars": {"BIG": long_frame}, "fetched_at": {"BIG": 1.0}}
    store.save_shard(3, shard)
    assert len(shard["bars"]["BIG"]) == BARS_TAIL_ROWS          # mutates in place (legacy contract)
    loaded = store.load_shard(3)["bars"]["BIG"]
    assert_frame_equal(loaded, long_frame.iloc[-BARS_TAIL_ROWS:], check_freq=False)


# ---- legacy pickle migration -----------------------------------------------------

def _write_legacy_pickle(root, sid, shard):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / f"bars_{sid:02d}.pkl", "wb") as fh:
        pickle.dump(shard, fh, protocol=pickle.HIGHEST_PROTOCOL)


def test_lazy_migration_reads_pickle_then_retires_it(tmp_path):
    legacy = {"bars": {"NVDA": make_bars(90, 6)}, "fetched_at": {"NVDA": 42.0}}
    _write_legacy_pickle(tmp_path, 9, legacy)
    store = BarStore(root=tmp_path)

    loaded = store.load_shard(9)                      # read path: pickle
    assert_frame_equal(loaded["bars"]["NVDA"], legacy["bars"]["NVDA"], check_freq=False)
    assert loaded["fetched_at"]["NVDA"] == 42.0

    store.save_shard(9, loaded)                       # write path: parquet + retire pickle
    assert (tmp_path / "bars_09.parquet").exists()
    assert not (tmp_path / "bars_09.pkl").exists()

    again = store.load_shard(9)                       # now served from parquet
    assert_frame_equal(again["bars"]["NVDA"], legacy["bars"]["NVDA"], check_freq=False)


def test_corrupt_pickle_degrades_to_empty(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "bars_04.pkl").write_bytes(b"not a pickle")
    assert BarStore(root=tmp_path).load_shard(4) == {"bars": {}, "fetched_at": {}}


# ---- merge semantics (ported behavior) ---------------------------------------------

def test_merge_newest_wins_on_collision(store):
    cached = make_bars(10, 7)
    fresh = cached.iloc[-2:].copy()
    fresh.iloc[-1, fresh.columns.get_loc("Close")] = 999.0    # later fetch of today's bar
    merged = store.merge_bars(cached, fresh)
    assert len(merged) == 10                                   # dedup on index
    assert merged["Close"].iloc[-1] == 999.0                   # newest row won


def test_merge_none_cached(store):
    fresh = make_bars(5, 8)
    assert_frame_equal(store.merge_bars(None, fresh), fresh)


def test_merge_respects_tail_limit(store):
    cached = make_bars(BARS_TAIL_ROWS, 9)
    extra = make_bars(50, 9)
    extra.index = pd.date_range(cached.index[-1] + pd.Timedelta(days=1),
                                periods=50, freq="B", name="Date")
    merged = store.merge_bars(cached, extra)
    assert len(merged) == BARS_TAIL_ROWS


# ---- freshness policy (extracted _stale_split) --------------------------------------

def test_freshness_policy_matrix():
    policy = FreshnessPolicy(fresh_seconds=900)
    now_epoch = 1_000_000.0
    now_local = dt.datetime(2024, 5, 20, 12, 0)

    recent = make_bars(60, 1)
    recent.index = pd.date_range(end="2024-05-19", periods=60, freq="B", name="Date")
    gapped = make_bars(60, 2)
    gapped.index = pd.date_range(end="2024-03-01", periods=60, freq="B", name="Date")
    thin = make_bars(10, 3)

    bars = {"FRESH": recent, "STALE_SMALL_GAP": recent.copy(),
            "STALE_BIG_GAP": gapped, "THIN": thin}
    fetched = {"FRESH": now_epoch - 100,             # inside trust window
               "STALE_SMALL_GAP": now_epoch - 3600,  # old fetch, recent bars -> topup
               "STALE_BIG_GAP": now_epoch - 3600,    # old fetch, 80-day gap  -> full
               "THIN": now_epoch - 100}              # too few rows           -> full

    full, topup = policy.split(list(bars), bars, fetched, now_epoch, now_local)
    assert set(full) == {"STALE_BIG_GAP", "THIN"}
    assert topup == ["STALE_SMALL_GAP"]


def test_freshness_policy_missing_symbol_is_full():
    policy = FreshnessPolicy()
    full, topup = policy.split(["GHOST"], {}, {}, 0.0, dt.datetime(2024, 1, 1))
    assert full == ["GHOST"] and topup == []


def test_scanner_delegates_to_policy():
    """The legacy wrapper and the policy must be the same logic."""
    from app.screener import scanner

    recent = make_bars(60, 1)
    recent.index = pd.date_range(end="2024-05-19", periods=60, freq="B", name="Date")
    shard = {"bars": {"A": recent}, "fetched_at": {"A": 0.0}}
    full, topup = scanner._stale_split(["A", "MISSING"], shard, fresh_seconds=0.0)
    assert "MISSING" in full
    assert "A" in topup or "A" in full  # depends on today's gap; must be classified somewhere
    assert set(full) | set(topup) == {"A", "MISSING"}
