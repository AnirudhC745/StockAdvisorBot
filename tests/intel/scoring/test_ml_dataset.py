"""Milestone 13 gates: t+1-open label mechanics, purged walk-forward +
embargo leak detector (first-class), the PIT/reconstruction dataset
builder, reconstruction honesty rules, shuffled-label AUC, and the CLI."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from app.intel.data.pit import PointInTimeStore
from app.intel.features import builtin  # noqa: F401 — populate registry
from app.intel.scoring.ml.dataset import (
    bar_derived_engines,
    build_dataset,
    features_from_pit,
    main as dataset_main,
    reconstruct_features,
)
from app.intel.scoring.ml.labels import (
    forward_excess_returns,
    forward_open_return_pct,
    quantile_bin,
)
from app.intel.scoring.ml.validate import (
    Split,
    embargo_violations,
    purged_walk_forward,
)

IDX = pd.date_range(end="2026-07-10", periods=320, freq="B", name="Date")


def make_bars(closes, opens=None):
    closes = np.asarray(closes, dtype=float)
    opens = closes if opens is None else np.asarray(opens, dtype=float)
    idx = IDX[-len(closes):]
    return pd.DataFrame({"Open": opens, "High": closes + 1,
                         "Low": np.maximum(closes - 1, 0.01),
                         "Close": closes, "Volume": 1e6}, index=idx)


# ---- label mechanics ---------------------------------------------------------------

def test_label_enters_at_next_open_not_todays_prices():
    """The classic leak: a signal at t's close must trade at t+1's open.
    Day t+1 gaps +50% at the open; a label using t's prices would see that
    gain — the honest label must NOT."""
    opens = np.full(320, 100.0)
    t_pos = 200
    opens[t_pos + 1:] = 150.0                     # gap on t+1's open, then flat
    series = pd.Series(opens, index=IDX)
    t = IDX[t_pos]
    ret = forward_open_return_pct(series, pd.Timestamp(t), horizon_bars=21)
    assert ret == pytest.approx(0.0), \
        "entry at t+1 open (150) -> exit (150): the gap is NOT capturable"


def test_label_oracle_and_excess():
    opens = np.full(320, 100.0)
    opens[241:] = 110.0                            # +10% from position 241 on
    sym = make_bars(opens, opens)
    flat = make_bars(np.full(320, 50.0))
    t = pd.Timestamp(IDX[219])                     # entry pos 220, exit pos 241
    excess = forward_excess_returns({"SYM": sym, "FLAT": flat},
                                    flat["Open"], [t], horizon_bars=21)
    assert excess[(t, "SYM")] == pytest.approx(10.0)
    assert excess[(t, "FLAT")] == pytest.approx(0.0)


def test_unlabelable_tail_is_nan():
    series = pd.Series(np.full(320, 100.0), index=IDX)
    late = pd.Timestamp(IDX[-5])                   # only 4 future bars < 21
    assert math.isnan(forward_open_return_pct(series, late, 21))


def test_quantile_bins_are_per_date_and_balanced():
    dates = [pd.Timestamp("2026-06-01"), pd.Timestamp("2026-06-02")]
    rows = {}
    for d in dates:
        for i in range(10):
            rows[(d, f"S{i}")] = float(i)
    excess = pd.Series(rows)
    excess.index.names = ["as_of", "symbol"]
    excess[(dates[1], "S9")] = math.nan            # NaN stays NaN
    bins = quantile_bin(excess, bins=5)
    day1 = bins.xs(dates[0], level="as_of")
    assert sorted(day1.value_counts()) == [2, 2, 2, 2, 2]
    assert day1["S0"] == 0.0 and day1["S9"] == 4.0
    assert math.isnan(bins[(dates[1], "S9")])


# ---- purged walk-forward + the leak detector -----------------------------------------

GRID = list(pd.date_range("2025-01-01", periods=200, freq="B"))


def test_purged_splits_are_clean_and_chronological():
    splits = purged_walk_forward(GRID, n_splits=4, horizon_bars=21)
    assert len(splits) == 4
    for s in splits:
        assert max(s.train_dates) < min(s.val_dates)
    assert embargo_violations(splits, GRID, horizon_bars=21) == [], \
        "our own splits must satisfy our own detector"
    # Expanding window: later folds train on strictly more history.
    assert len(splits[1].train_dates) > len(splits[0].train_dates)


def test_embargo_detector_fires_on_constructed_leak():
    """ROADMAP M13 acceptance: build a deliberately leaky split — a train
    date whose 21-bar label window reaches into validation — and the
    detector must fire."""
    leaky = Split(train_dates=(pd.Timestamp(GRID[99]),),   # adjacent to val
                  val_dates=(pd.Timestamp(GRID[100]),))
    found = embargo_violations([leaky], GRID, horizon_bars=21)
    assert found == [(pd.Timestamp(GRID[99]), pd.Timestamp(GRID[100]))]

    clean = Split(train_dates=(pd.Timestamp(GRID[50]),),
                  val_dates=(pd.Timestamp(GRID[100]),))    # 50 bars apart
    assert embargo_violations([clean], GRID, horizon_bars=21) == []


def test_embargo_shorter_than_horizon_is_refused():
    with pytest.raises(ValueError, match="embargo"):
        purged_walk_forward(GRID, n_splits=2, horizon_bars=21, embargo_bars=5)


def test_off_grid_split_date_is_an_error():
    ghost = Split(train_dates=(pd.Timestamp("1999-01-04"),),
                  val_dates=(pd.Timestamp(GRID[100]),))
    with pytest.raises(ValueError, match="not on the dataset's date grid"):
        embargo_violations([ghost], GRID)


# ---- dataset builder -----------------------------------------------------------------

N_SYMS = 8


@pytest.fixture(scope="module")
def universe():
    rng = np.random.default_rng(13)
    bars = {}
    for i in range(N_SYMS):
        closes = np.maximum(100 + rng.normal(0, 1, 320).cumsum() + i, 1.0)
        bars[f"EQ{i}"] = make_bars(closes, closes * (1 + rng.normal(0, 0.001, 320)))
    bench = make_bars(np.maximum(400 + rng.normal(0, 2, 320).cumsum(), 1.0))
    return bars, bench


@pytest.fixture
def seeded_pit(tmp_path, universe):
    """A PIT store with real engine output for 3 historical dates, plus a
    news column so we can prove reconstruction never fills it."""
    bars, bench = universe
    pit = PointInTimeStore(tmp_path / "intel")
    pit_dates = [IDX[250], IDX[255], IDX[260]]
    from app.intel.features.registry import engine_registry
    tech = engine_registry.get("technical")
    from app.intel.features.base import SweepContext
    from app.intel.scoring.ml.dataset import _truncate_bars
    for d in pit_dates:
        ctx = SweepContext(as_of=pd.Timestamp(d))
        frame = tech.compute(ctx, _truncate_bars(bars, pd.Timestamp(d))).df
        pit.append(frame, dataset="features", as_of=d, key="technical")
        news = pd.DataFrame({"news_net_signal_7d": 1.0},
                            index=pd.Index([s for s in list(bars)[:3]],
                                           name="symbol"))
        pit.append(news.astype("float32"), dataset="features", as_of=d,
                   key="news")
    return pit, [pd.Timestamp(d) for d in pit_dates]


def test_bar_derived_set_excludes_payload_engines():
    keys = {e.key for e in bar_derived_engines()}
    assert {"technical", "structure", "trend_rs", "volume_flow", "patterns",
            "macro"} <= keys
    assert not ({"news", "fundamentals", "earnings", "insider", "options"}
                & keys), "payload pillars must NEVER be reconstructable"


def test_build_dataset_from_pit_and_reconstruction(universe, seeded_pit):
    bars, bench = universe
    pit, pit_dates = seeded_pit
    rec_dates = [pd.Timestamp(IDX[240]), pd.Timestamp(IDX[245]),
                 pit_dates[0]]                     # overlap: PIT must win

    ds = build_dataset(pit, bars, bench["Open"],
                       reconstruct_dates=rec_dates,
                       benchmark_close=bench["Close"])
    frame = ds.frame

    assert frame.index.names == ["as_of", "symbol"]
    assert frame["label_bin"].notna().all(), "every kept row is labeled"
    assert set(np.unique(frame["label_bin"])) <= set(range(5))

    # Provenance: PIT rows real, reconstruction-only dates flagged.
    by_date = frame.groupby(level="as_of")["reconstructed"].all()
    assert by_date[pd.Timestamp(IDX[240])]
    assert not by_date[pit_dates[0]], "PIT beats reconstruction on overlap"

    # Honesty: reconstructed rows must NEVER carry payload-pillar values.
    rec_rows = frame[frame["reconstructed"]]
    assert rec_rows["news_net_signal_7d"].isna().all(), \
        "no honest news history exists for reconstructed dates"
    pit_rows = frame[~frame["reconstructed"]]
    assert pit_rows["news_net_signal_7d"].notna().any()

    # Card contents (the CLI's data card).
    card = ds.card
    assert card["rows"] == len(frame) and card["features"] >= 80
    assert sum(float(v) for v in card["label_balance"].values()) == \
        pytest.approx(1.0)
    assert 0 < card["reconstructed_share"] < 1
    assert card["pillar_coverage"]["technical"] == 1.0
    assert card["pillar_coverage"]["news"] < 1.0


def test_reconstruction_is_truncation_invariant(universe):
    """The lookahead gate for THIS module's slicing: reconstructing date D
    from full bars must equal reconstructing from bars cut at D."""
    bars, bench = universe
    d = pd.Timestamp(IDX[240])
    small = {s: bars[s] for s in list(bars)[:3]}
    cut = {s: f.loc[:d] for s, f in small.items()}
    full_rec = reconstruct_features(small, [d], benchmark_close=bench["Close"])
    cut_rec = reconstruct_features(cut, [d],
                                   benchmark_close=bench["Close"].loc[:d])
    pd.testing.assert_frame_equal(full_rec, cut_rec)


def test_empty_everything_is_an_error(universe, tmp_path):
    bars, bench = universe
    empty_pit = PointInTimeStore(tmp_path / "nothing")
    with pytest.raises(ValueError, match="no features"):
        build_dataset(empty_pit, bars, bench["Open"])


# ---- leakage: shuffled labels carry no signal ------------------------------------------

def test_shuffled_label_auc_is_chance(universe):
    """ROADMAP M13 acceptance: shuffle the labels, train a real model on
    the training folds — AUC on validation must be ~0.5. If it isn't, the
    pipeline itself is leaking (row order, index artifacts, ...)."""
    sklearn = pytest.importorskip("sklearn")  # noqa: F841 — ml extra
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    bars, bench = universe
    rec_dates = list(IDX[120:265:2])
    ds = build_dataset(None, bars, bench["Open"],
                       reconstruct_dates=rec_dates,
                       benchmark_close=bench["Close"])
    frame = ds.frame
    dates = frame.index.get_level_values("as_of").unique()
    splits = purged_walk_forward(dates, n_splits=2, horizon_bars=21)
    split = splits[-1]

    rng = np.random.default_rng(99)
    X = frame[list(ds.feature_columns)].astype("float32")
    y = (frame["label_bin"] >= 3).to_numpy().astype(int)
    y_shuffled = rng.permutation(y)

    train_mask = frame.index.get_level_values("as_of").isin(split.train_dates)
    val_mask = frame.index.get_level_values("as_of").isin(split.val_dates)
    # sklearn's HGB binner chokes on columns with a single distinct value
    # IN THE TRAINING FOLD (sliding_window_view over 1 element); constant
    # columns carry no information anyway, so drop them before the fit.
    X = X.loc[:, X[train_mask].nunique(dropna=True) >= 2]
    model = HistGradientBoostingClassifier(max_iter=40, random_state=7)
    model.fit(X[train_mask], y_shuffled[train_mask])
    proba = model.predict_proba(X[val_mask])[:, 1]
    auc = roc_auc_score(y_shuffled[val_mask], proba)
    assert 0.35 < auc < 0.65, \
        f"shuffled-label AUC {auc:.3f} deviates from chance — pipeline leak"


# ---- CLI ------------------------------------------------------------------------------

def test_cli_end_to_end(universe, seeded_pit, tmp_path):
    """The notebook-free acceptance path: point the CLI at fixture stores,
    get dataset/train/val parquet + a data card with a clean leak check."""
    bars, bench = universe
    pit, _pit_dates = seeded_pit

    from app.intel.data.bars import BarStore
    bars_root = tmp_path / "bars"
    store = BarStore(root=bars_root)
    for sid in range(store.shard_count):
        shard_symbols = [s for s in bars if store.shard_id(s) == sid]
        if not shard_symbols and store.shard_id("SPY") != sid:
            continue
        shard = {"bars": {s: bars[s] for s in shard_symbols},
                 "fetched_at": {}, "meta": {}}
        if store.shard_id("SPY") == sid:
            shard["bars"]["SPY"] = bench
        store.save_shard(sid, shard)

    out = tmp_path / "out"
    code = dataset_main([
        "--out", str(out), "--pit-root", str(pit.root),
        "--bars-root", str(bars_root),
        "--reconstruct-days", "140", "--splits", "2"])
    assert code == 0
    assert (out / "dataset.parquet").exists()
    card = json.loads((out / "data_card.json").read_text())
    assert card["leak_check"] == "clean"
    assert card["train_rows"] > 0 and card["val_rows"] > 0
    assert card["rows"] == card["train_rows"] + card["val_rows"] or \
        card["rows"] >= card["train_rows"] + card["val_rows"]
    train = pd.read_parquet(out / "train.parquet")
    val = pd.read_parquet(out / "val.parquet")
    assert train.index.get_level_values("as_of").max() < \
        val.index.get_level_values("as_of").min()
