import datetime as dt

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.intel.core.errors import StoreError
from app.intel.data.pit import PointInTimeStore


def features(symbols, **cols):
    return pd.DataFrame(cols, index=pd.Index(symbols, name="symbol"))


@pytest.fixture
def store(tmp_path):
    return PointInTimeStore(root=tmp_path)


def test_append_and_exact_as_of(store):
    frame = features(["AAPL", "MSFT"], rsi14=[55.0, 62.0])
    store.append(frame, dataset="features", as_of="2026-07-10", key="technical")
    got = store.as_of("features", "2026-07-10", key="technical")
    assert_frame_equal(got, frame)


def test_as_of_falls_back_to_latest_earlier_partition(store):
    old = features(["AAPL"], rsi14=[50.0])
    new = features(["AAPL"], rsi14=[60.0])
    store.append(old, dataset="features", as_of="2026-07-01", key="technical")
    store.append(new, dataset="features", as_of="2026-07-08", key="technical")

    assert store.as_of("features", "2026-07-05", key="technical")["rsi14"].iloc[0] == 50.0
    assert store.as_of("features", "2026-07-08", key="technical")["rsi14"].iloc[0] == 60.0
    assert store.as_of("features", "2026-12-31", key="technical")["rsi14"].iloc[0] == 60.0
    assert store.as_of("features", "2026-06-30", key="technical") is None


def test_same_day_append_is_idempotent_overwrite(store):
    first = features(["AAPL"], rsi14=[50.0])
    second = features(["AAPL"], rsi14=[51.5])
    store.append(first, dataset="features", as_of="2026-07-10", key="technical")
    store.append(second, dataset="features", as_of="2026-07-10", key="technical")
    got = store.as_of("features", "2026-07-10", key="technical")
    assert got["rsi14"].iloc[0] == 51.5
    assert store.dates("features") == [dt.date(2026, 7, 10)]     # still one partition


def test_earlier_days_untouched_by_later_appends(store):
    day1 = features(["AAPL"], rsi14=[50.0])
    store.append(day1, dataset="features", as_of="2026-07-01", key="technical")
    store.append(features(["AAPL"], rsi14=[99.0]),
                 dataset="features", as_of="2026-07-02", key="technical")
    assert_frame_equal(store.as_of("features", "2026-07-01", key="technical"), day1)


def test_keyless_as_of_joins_all_engines(store):
    store.append(features(["AAPL", "MSFT"], rsi14=[55.0, 62.0]),
                 dataset="features", as_of="2026-07-10", key="technical")
    store.append(features(["AAPL", "NVDA"], rel_vol=[1.2, 3.4]),
                 dataset="features", as_of="2026-07-10", key="volume")
    joined = store.as_of("features", "2026-07-10")
    assert set(joined.columns) == {"rsi14", "rel_vol"}
    assert set(joined.index) == {"AAPL", "MSFT", "NVDA"}         # outer join
    assert pd.isna(joined.loc["NVDA", "rsi14"])                   # absent = NaN, never invented


def test_history_long_frame(store):
    for day, value in [("2026-07-01", 50.0), ("2026-07-02", 55.0), ("2026-07-03", 60.0)]:
        store.append(features(["AAPL"], rsi14=[value]),
                     dataset="features", as_of=day, key="technical")
    hist = store.history("features", key="technical", start="2026-07-02")
    assert list(hist["rsi14"]) == [55.0, 60.0]
    assert list(hist["as_of"].dt.date) == [dt.date(2026, 7, 2), dt.date(2026, 7, 3)]


def test_retention_prunes_old_partitions(store):
    for day in ["2026-01-01", "2026-06-01", "2026-07-10"]:
        store.append(features(["AAPL"], x=[1.0]), dataset="scores", as_of=day, key="s")
    removed = store.retention("scores", keep_days=30, today="2026-07-15")
    assert removed == 2
    assert store.dates("scores") == [dt.date(2026, 7, 10)]


def test_missing_dataset(store):
    assert store.dates("nope") == []
    assert store.as_of("nope", "2026-07-10") is None
    assert store.history("nope", key="k").empty


def test_invalid_key_rejected(store):
    with pytest.raises(StoreError):
        store.append(features(["A"], x=[1.0]), dataset="d", as_of="2026-07-10", key="../evil")
