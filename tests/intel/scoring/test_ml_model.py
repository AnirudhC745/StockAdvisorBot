"""Milestone 14 gates: training on a planted signal, calibration,
artifact round-trip, the Contribution graft's honesty rules, blend
identity at w=0 / additivity at w>0, sweep shadow persistence, and the
champion/challenger report."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # the whole file exercises the ml extra

from app.intel.scoring.explain import CENTER, Contribution, ScoreCard
from app.intel.scoring.ml.dataset import MLDataset
from app.intel.scoring.ml.model import (
    MetaModel,
    blend_cards,
    compare_models,
    list_models,
    load_metrics,
    load_model,
    main as model_main,
    ml_contribution,
    save_model,
    train_meta_model,
)

N_DATES = 120
N_SYMS = 12
SEED = 7


@pytest.fixture(scope="module")
def planted_dataset():
    """A dataset whose `alpha` feature genuinely predicts the top bin and
    whose `noise_*` features don't — learnable, so AUC gates mean something."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2026-01-01", periods=N_DATES, freq="B")
    rows, index = [], []
    for d in dates:
        alpha = rng.normal(0, 1, N_SYMS)
        excess = 2.0 * alpha + rng.normal(0, 0.8, N_SYMS)   # signal >> noise
        order = np.argsort(np.argsort(excess))
        label = np.floor(order / N_SYMS * 5).clip(0, 4)
        for i in range(N_SYMS):
            rows.append({"alpha": alpha[i],
                         "noise_a": rng.normal(), "noise_b": rng.normal(),
                         "excess_ret_pct": excess[i],
                         "label_bin": float(label[i]),
                         "reconstructed": False})
            index.append((d, f"EQ{i:02d}"))
    frame = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(
        index, names=["as_of", "symbol"]))
    return MLDataset(frame=frame,
                     feature_columns=("alpha", "noise_a", "noise_b"),
                     card={})


@pytest.fixture(scope="module")
def trained(planted_dataset):
    return train_meta_model(planted_dataset, n_splits=3, max_iter=60,
                            seed=SEED, now=pd.Timestamp("2026-07-16"))


# ---- training + calibration ----------------------------------------------------------

def test_planted_signal_is_learned(trained):
    model, metrics = trained
    assert metrics["holdout_auc"] > 0.75, "the planted alpha must be found"
    assert all(f["auc"] > 0.6 for f in metrics["cv_folds"])
    assert "alpha" in metrics["importances"]
    top = max(metrics["importances"], key=metrics["importances"].get)
    assert top == "alpha", "permutation importance must rank the real signal first"


def test_metrics_artifact_contract(trained):
    model, metrics = trained
    assert metrics["model_id"] == model.model_id
    assert metrics["train_span"] == ["2026-01-01", "2026-06-17"]
    assert metrics["label"].startswith("label_bin == 4")
    assert metrics["calibration_curve"], "curve must be populated"
    assert metrics["holdout_brier_calibrated"] <= \
        metrics["holdout_brier_raw"] + 0.02, \
        "isotonic calibration must not make probabilities materially worse"


def test_predictions_are_deterministic_and_bounded(planted_dataset, trained):
    model, _ = trained
    X = planted_dataset.frame[list(planted_dataset.feature_columns)]
    p1, p2 = model.predict_proba(X), model.predict_proba(X)
    pd.testing.assert_series_equal(p1, p2)
    assert ((p1 >= 0) & (p1 <= 1)).all()
    assert model.score(X).between(0, 100).all()


def test_missing_and_extra_columns_are_tolerated(trained):
    model, _ = trained
    X = pd.DataFrame({"alpha": [2.0, -2.0], "bogus": [1.0, 1.0]},
                     index=["HI", "LO"])                 # noise_* absent -> NaN
    probs = model.predict_proba(X)
    assert probs["HI"] > probs["LO"], "high alpha must outrank low alpha"


# ---- artifact store ------------------------------------------------------------------

def test_save_load_round_trip(planted_dataset, trained, tmp_path):
    model, metrics = trained
    target = save_model(model, metrics, tmp_path)
    assert (target / "model.pkl").exists() and (target / "metrics.json").exists()
    assert list_models(tmp_path) == [model.model_id]

    loaded = load_model(tmp_path)                        # newest by default
    X = planted_dataset.frame[list(planted_dataset.feature_columns)].head(20)
    pd.testing.assert_series_equal(model.predict_proba(X),
                                   loaded.predict_proba(X))
    assert load_metrics(tmp_path, model.model_id)["model_id"] == model.model_id
    with pytest.raises(FileNotFoundError, match="ghost"):
        load_model(tmp_path, "ghost")


# ---- explainability graft ------------------------------------------------------------

def make_rule_card(symbol="EQ00", total=65.0):
    child = Contribution(name="ret_1m_pct", weight=1.0, points=total - CENTER,
                         raw=5.0, normalized=1.0)
    pillar = Contribution(name="technical", weight=1.0, points=total - CENTER,
                          children=(child,))
    return ScoreCard(symbol=symbol, as_of=pd.Timestamp("2026-07-10"),
                     total=total, total_unclipped=total, pillars=(pillar,))


def test_ml_contribution_is_honest(trained):
    model, _ = trained
    row = pd.Series({"alpha": 1.5, "noise_a": 0.0})
    node = ml_contribution(model, row, prob=0.8, weight=0.3)
    assert node.name == "ml"
    assert node.points == pytest.approx(0.3 * (80.0 - CENTER))
    assert node.normalized == 0.8
    assert any(c.name == "alpha" and c.raw == 1.5 for c in node.children)
    assert all(c.points == 0.0 for c in node.children), \
        "no SHAP -> no per-row attribution -> children carry ZERO points"


def test_blend_identity_at_zero_and_additivity_above(trained):
    model, _ = trained
    cards = [make_rule_card()]
    probs = pd.Series({"EQ00": 0.9})

    assert blend_cards(cards, probs, model, 0.0) is cards, \
        "w=0 must be the identity — ROADMAP: only changes scores when enabled"

    blended = blend_cards(cards, probs, model, 0.3)[0]
    expected = 0.7 * 65.0 + 0.3 * 90.0
    assert blended.total_unclipped == pytest.approx(expected)
    assert blended.total_unclipped == pytest.approx(
        CENTER + sum(p.points for p in blended.pillars)), "additivity EXACT"
    assert any(p.name == "ml" for p in blended.pillars)
    assert blended.explain()                              # same renderer works

    no_read = blend_cards([make_rule_card("GHOST")], probs, model, 0.3)[0]
    assert no_read.total == 65.0, "symbols without an ML read keep rule scores"


# ---- sweep integration: shadow + gated blend ------------------------------------------

def sweep_fixture():
    rng = np.random.default_rng(4)
    idx = pd.date_range(end="2026-07-10", periods=320, freq="B", name="Date")
    bars = {}
    for i in range(10):
        close = np.maximum(100 + rng.normal(0, 1, 320).cumsum(), 1.0)
        bars[f"EQ{i:02d}"] = pd.DataFrame(
            {"Open": close, "High": close + 1, "Low": close - 1,
             "Close": close, "Volume": 1e6}, index=idx)
    return bars


@pytest.fixture(scope="module")
def sweep_model(planted_dataset):
    """A model trained on REAL sweep column names (ret_1m_pct carries the
    planted signal; rsi_14 the noise), so sweep features feed it honestly."""
    frame = planted_dataset.frame.rename(columns={
        "alpha": "ret_1m_pct", "noise_a": "rsi_14", "noise_b": "adx_14"})
    ds = MLDataset(frame=frame,
                   feature_columns=("ret_1m_pct", "rsi_14", "adx_14"),
                   card={})
    model, _metrics = train_meta_model(ds, n_splits=3, max_iter=30, seed=SEED,
                                       now=pd.Timestamp("2026-07-16"))
    return model


def test_sweep_shadow_persists_and_w0_is_inert(tmp_path, sweep_model):
    from app.intel.core.config import load_config
    from app.intel.data.pit import PointInTimeStore
    from app.intel.orchestration.sweep import UniverseSweep

    bars = sweep_fixture()
    as_of = pd.Timestamp("2026-07-10")
    model = sweep_model

    pit = PointInTimeStore(tmp_path / "intel")
    plain = UniverseSweep(load_config(path=None), pit=None)
    _f, plain_cards, plain_report = plain.run(bars, as_of=as_of)

    shadow = UniverseSweep(load_config(path=None), pit=pit, ml_model=model)
    _f, shadow_cards, report = shadow.run(bars, as_of=as_of)

    # Shadow persisted beside rule scores, report stamped…
    stored = pit.as_of("scores", as_of, key="ml_shadow")
    assert stored is not None and {"ml_prob", "ml_score"} <= set(stored.columns)
    assert len(stored) == len(bars)
    assert report.ml_model_id == model.model_id
    # …and the user-facing scores are UNTOUCHED at w=0.
    for a, b in zip(plain_cards, shadow_cards):
        assert a.total == b.total and a.pillars == b.pillars
    assert plain_report.ml_model_id is None


def test_sweep_blend_changes_scores_only_when_enabled(tmp_path, sweep_model):
    from app.intel.core.config import load_config
    from app.intel.orchestration.sweep import UniverseSweep

    bars = sweep_fixture()
    as_of = pd.Timestamp("2026-07-10")
    model = sweep_model

    base = UniverseSweep(load_config(path=None), ml_model=model)
    _f, base_cards, _r = base.run(bars, as_of=as_of)

    blended = UniverseSweep(
        load_config(path=None,
                    overrides={"scoring": {"ml_blend_weight": 0.3}}),
        ml_model=model)
    _f, blend_cards_out, _r = blended.run(bars, as_of=as_of)

    assert any(a.total != b.total
               for a, b in zip(base_cards, blend_cards_out)), \
        "an enabled blend must actually move totals"
    for card in blend_cards_out:
        assert any(p.name == "ml" for p in card.pillars)
        assert card.total_unclipped == pytest.approx(
            CENTER + sum(p.points for p in card.pillars))


# ---- champion/challenger + CLI --------------------------------------------------------

def test_champion_challenger_report(planted_dataset, trained, tmp_path):
    model_a, metrics_a = trained
    save_model(model_a, metrics_a, tmp_path)
    model_b, metrics_b = train_meta_model(
        planted_dataset, n_splits=3, max_iter=10, seed=99,
        now=pd.Timestamp("2026-07-17"))                  # weaker challenger
    save_model(model_b, metrics_b, tmp_path)

    report = compare_models(tmp_path, planted_dataset)
    assert report["models"]["champion"]["model_id"] == model_a.model_id
    assert report["models"]["challenger"]["model_id"] == model_b.model_id
    assert report["winner"] in ("champion", "challenger")
    assert report["holdout"]["rows"] > 0


def test_cli_trains_and_reports(planted_dataset, tmp_path, capsys):
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir()
    planted_dataset.frame.to_parquet(dataset_dir / "dataset.parquet")

    code = model_main(["--dataset", str(dataset_dir),
                       "--models-root", str(tmp_path / "intel"),
                       "--splits", "3", "--max-iter", "30"])
    assert code == 0
    models = list_models(tmp_path / "intel")
    assert len(models) == 1
    printed = capsys.readouterr().out
    assert "holdout_auc" in printed and models[0] in printed
