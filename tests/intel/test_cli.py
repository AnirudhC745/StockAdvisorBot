"""Milestone 18 gates: the headless CLI end-to-end over fixture stores
(sweep -> PIT, score, report incl. edge-triggered proposals), and the
atomic-artifact audit."""

import numpy as np
import pandas as pd
import pytest

from app.intel.__main__ import main as intel_main
from app.intel.data.bars import BarStore
from app.intel.data.pit import PointInTimeStore

IDX = pd.date_range(end="2026-07-10", periods=320, freq="B", name="Date")


@pytest.fixture
def stores(tmp_path):
    """A miniature screener bar store (6 symbols + SPY) + empty PIT root."""
    rng = np.random.default_rng(11)
    bars_root = tmp_path / "bars"
    store = BarStore(root=bars_root)
    frames = {}
    for i in range(6):
        close = np.maximum(100 + rng.normal(0, 1, 320).cumsum(), 1.0)
        spread = np.abs(rng.normal(0, 0.5, 320)) + 0.1
        frames[f"EQ{i}"] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + spread,
             "Low": close - spread, "Close": close,
             "Volume": 1e6 + rng.integers(0, 5e5, 320)}, index=IDX)
    spy = np.maximum(400 + rng.normal(0, 2, 320).cumsum(), 1.0)
    frames["SPY"] = pd.DataFrame(
        {"Open": spy, "High": spy + 1, "Low": spy - 1, "Close": spy,
         "Volume": 1e7}, index=IDX)
    for sid in range(store.shard_count):
        members = {s: f for s, f in frames.items()
                   if store.shard_id(s) == sid}
        if members:
            store.save_shard(sid, {"bars": members, "fetched_at": {},
                                   "meta": {}})
    return bars_root, tmp_path / "intel"


def run_cli(*argv) -> int:
    return intel_main(list(argv))


def test_sweep_score_report_end_to_end(stores, capsys):
    bars_root, pit_root = stores

    # 1. sweep: offline (no network payloads), writes PIT partitions.
    assert run_cli("sweep", "--offline",
                   "--bars-root", str(bars_root),
                   "--pit-root", str(pit_root)) == 0
    out = capsys.readouterr().out
    assert "6/6 symbols" in out
    pit = PointInTimeStore(pit_root)
    assert pit.dates("scores"), "sweep must persist score partitions"
    assert pit.as_of("scores", pit.dates("scores")[-1],
                     key="composite") is not None

    # 2. score: prints the persisted table, with pillar attribution.
    assert run_cli("score", "--pit-root", str(pit_root)) == 0
    out = capsys.readouterr().out
    assert "scores as of" in out and "EQ" in out

    assert run_cli("score", "EQ0", "--pit-root", str(pit_root)) == 0
    out = capsys.readouterr().out
    assert "EQ0" in out

    # 3. report: digest prints; proposals are edge-triggered (2nd run quiet).
    assert run_cli("report", "--bars-root", str(bars_root),
                   "--pit-root", str(pit_root)) == 0
    first = capsys.readouterr().out
    assert "Intel daily report" in first and "Top" in first

    assert run_cli("report", "--bars-root", str(bars_root),
                   "--pit-root", str(pit_root)) == 0
    second = capsys.readouterr().out
    assert "New paper-book proposals" not in second, \
        "the same standing conditions must not re-propose"


def test_sweep_without_bars_fails_cleanly(tmp_path, capsys):
    code = run_cli("sweep", "--offline",
                   "--bars-root", str(tmp_path / "empty"),
                   "--pit-root", str(tmp_path / "intel"))
    assert code == 1
    assert "No cached bars" in capsys.readouterr().out


def test_score_without_history_fails_cleanly(tmp_path, capsys):
    code = run_cli("score", "--pit-root", str(tmp_path / "intel"))
    assert code == 1
    assert "No persisted scores" in capsys.readouterr().out


def test_model_artifacts_have_no_tmp_droppings(tmp_path):
    """M18 atomicity audit: a saved artifact dir contains exactly the
    final files — tmp files were renamed away, never left to be loaded."""
    pytest.importorskip("sklearn")
    from app.intel.scoring.ml.dataset import MLDataset
    from app.intel.scoring.ml.model import save_model, train_meta_model

    rng = np.random.default_rng(1)
    dates = pd.date_range("2026-01-01", periods=100, freq="B")
    rows, index = [], []
    for d in dates:
        alpha = rng.normal(0, 1, 8)
        label = np.floor(np.argsort(np.argsort(alpha)) / 8 * 5).clip(0, 4)
        for i in range(8):
            rows.append({"alpha": alpha[i], "label_bin": float(label[i]),
                         "excess_ret_pct": alpha[i], "reconstructed": False})
            index.append((d, f"S{i}"))
    ds = MLDataset(
        frame=pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(
            index, names=["as_of", "symbol"])),
        feature_columns=("alpha",), card={})
    model, metrics = train_meta_model(ds, n_splits=2, max_iter=10,
                                      now=pd.Timestamp("2026-07-16"))
    target = save_model(model, metrics, tmp_path)
    names = sorted(p.name for p in target.iterdir())
    assert names == ["metrics.json", "model.pkl"], f"unexpected files: {names}"
