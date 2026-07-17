"""Meta-model (ARCHITECTURE §13 Phase B, Milestone 14).

sklearn HistGradientBoostingClassifier (the `ml` extra's only hard
requirement) trained on the M13 dataset with purged walk-forward CV,
isotonic-calibrated on out-of-fold predictions, versioned to
`intel/models/{id}/` with metrics.json. Scores flow in SHADOW mode
(persisted beside rule scores, never user-facing) until
`scoring.ml_blend_weight` is explicitly raised above 0 — and the blend is
expressed in the same additive Contribution tree the rule scorer uses:

    total = 50 + (1-w)·(rules-50) + w·(ml-50)

Explainability honesty: without SHAP there is no per-row attribution, so
the ML node's children carry the model's GLOBAL permutation importances
(weight = share) and the row's raw feature values — informative, never a
fabricated per-row decomposition. Their points are 0 by construction.

CLI:  python -m app.intel.scoring.ml.model --dataset DIR --models-root DIR
      trains on a M13 CLI output directory, saves a versioned artifact,
      and prints the metrics + champion/challenger comparison.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from app.intel.scoring.explain import CENTER, Contribution, ScoreCard
from app.intel.scoring.ml.dataset import LABEL_COLUMNS, MLDataset
from app.intel.scoring.ml.labels import DEFAULT_HORIZON_BARS
from app.intel.scoring.ml.validate import purged_walk_forward

MODELS_DIRNAME = "models"
TOP_IMPORTANCES = 25


class MLUnavailable(RuntimeError):
    """scikit-learn isn't installed — the `ml` extra is optional."""


def _sklearn():
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.isotonic import IsotonicRegression
        from sklearn.metrics import brier_score_loss, roc_auc_score
    except ImportError as exc:  # pragma: no cover — exercised only without extra
        raise MLUnavailable(
            "scikit-learn is not installed; install the ml extra "
            "(pip install 'stonks[ml]')") from exc
    return (HistGradientBoostingClassifier, permutation_importance,
            IsotonicRegression, brier_score_loss, roc_auc_score)


def _usable_columns(X: pd.DataFrame) -> list[str]:
    """sklearn's HGB binner crashes on single-distinct-value columns;
    constant columns carry no information anyway."""
    return list(X.columns[X.nunique(dropna=True) >= 2])


@dataclass(frozen=True)
class MetaModel:
    """A fitted, calibrated, versioned classifier. Pickled whole into its
    artifact dir (our own artifact, app-private — the pickle caveat about
    foreign files doesn't apply)."""

    classifier: object
    calibrator: object
    feature_columns: tuple[str, ...]
    model_id: str
    trained_span: tuple[str, str]
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, features: pd.DataFrame) -> pd.Series:
        """Calibrated P(top-bin) per row. Missing columns become NaN (HGB
        handles them natively); extra columns are ignored."""
        X = features.reindex(columns=list(self.feature_columns))
        raw = self.classifier.predict_proba(X.to_numpy(dtype="float32"))[:, 1]
        calibrated = self.calibrator.predict(raw)
        return pd.Series(np.clip(calibrated, 0.0, 1.0), index=features.index,
                         name="ml_prob")

    def score(self, features: pd.DataFrame) -> pd.Series:
        """0..100, blendable with the rule composite."""
        return (self.predict_proba(features) * 100.0).rename("ml_score")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train_meta_model(dataset: MLDataset, *, n_splits: int = 4,
                     horizon_bars: int = DEFAULT_HORIZON_BARS,
                     embargo_bars: int | None = None, max_iter: int = 200,
                     seed: int = 7, now: pd.Timestamp | None = None,
                     ) -> tuple[MetaModel, dict]:
    """Purged walk-forward training. Fold models produce out-of-fold
    predictions (CV AUCs + the calibrator's honest input); the final
    classifier trains on the LAST fold's training window and is judged on
    that fold's untouched validation slice (the holdout)."""
    (HGB, permutation_importance, IsotonicRegression, brier_score_loss,
     roc_auc_score) = _sklearn()

    frame = dataset.frame
    target_bin = int(np.nanmax(frame["label_bin"]))
    y_all = (frame["label_bin"] == target_bin).to_numpy(dtype=int)
    X_all = frame[list(dataset.feature_columns)].astype("float32")
    dates = frame.index.get_level_values("as_of")

    splits = purged_walk_forward(dates.unique(), n_splits=n_splits,
                                 horizon_bars=horizon_bars,
                                 embargo_bars=embargo_bars)

    fold_metrics = []
    oof_prob: list[np.ndarray] = []
    oof_y: list[np.ndarray] = []
    for k, split in enumerate(splits):
        tr = dates.isin(split.train_dates)
        va = dates.isin(split.val_dates)
        columns = _usable_columns(X_all.loc[tr])
        model = HGB(max_iter=max_iter, random_state=seed)
        model.fit(X_all.loc[tr, columns].to_numpy(dtype="float32"), y_all[tr])
        prob = model.predict_proba(
            X_all.loc[va, columns].to_numpy(dtype="float32"))[:, 1]
        auc = (float(roc_auc_score(y_all[va], prob))
               if len(np.unique(y_all[va])) > 1 else float("nan"))
        fold_metrics.append({"fold": k, "auc": auc,
                             "n_train": int(tr.sum()), "n_val": int(va.sum())})
        oof_prob.append(prob)
        oof_y.append(y_all[va])

    prob_pool = np.concatenate(oof_prob)
    y_pool = np.concatenate(oof_y)
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0,
                                    out_of_bounds="clip")
    calibrator.fit(prob_pool, y_pool)

    last = splits[-1]
    tr = dates.isin(last.train_dates)
    va = dates.isin(last.val_dates)
    columns = _usable_columns(X_all.loc[tr])
    final = HGB(max_iter=max_iter, random_state=seed)
    final.fit(X_all.loc[tr, columns].to_numpy(dtype="float32"), y_all[tr])

    raw_holdout = final.predict_proba(
        X_all.loc[va, columns].to_numpy(dtype="float32"))[:, 1]
    cal_holdout = np.clip(calibrator.predict(raw_holdout), 0.0, 1.0)
    holdout_auc = (float(roc_auc_score(y_all[va], raw_holdout))
                   if len(np.unique(y_all[va])) > 1 else float("nan"))

    perm = permutation_importance(
        final, X_all.loc[va, columns].to_numpy(dtype="float32"), y_all[va],
        n_repeats=3, random_state=seed)
    ranked = sorted(zip(columns, perm.importances_mean),
                    key=lambda kv: kv[1], reverse=True)
    importances = {name: round(float(value), 6)
                   for name, value in ranked[:TOP_IMPORTANCES] if value > 0}

    trained_at = (now if now is not None else pd.Timestamp.now()).isoformat()
    span = (str(dates.min().date()), str(dates.max().date()))
    digest = hashlib.sha1(
        f"{span}{len(frame)}{seed}{max_iter}{sorted(columns)}".encode()
    ).hexdigest()[:8]
    model_id = f"m{trained_at[:10].replace('-', '')}-{digest}"

    metrics = {
        "model_id": model_id,
        "trained_at": trained_at,
        "train_span": list(span),
        "rows": int(len(frame)),
        "features_used": len(columns),
        "label": f"label_bin == {target_bin} (top quantile vs rest)",
        "params": {"max_iter": max_iter, "seed": seed,
                   "n_splits": n_splits, "horizon_bars": horizon_bars},
        "cv_folds": fold_metrics,
        "holdout_auc": holdout_auc,
        "holdout_brier_raw": float(brier_score_loss(y_all[va], raw_holdout)),
        "holdout_brier_calibrated": float(brier_score_loss(y_all[va],
                                                           cal_holdout)),
        "calibration_curve": _calibration_curve(y_all[va], cal_holdout),
        "importances": importances,
        "reconstructed_share": (round(float(frame["reconstructed"].mean()), 4)
                                if "reconstructed" in frame else None),
    }
    meta_model = MetaModel(classifier=final, calibrator=calibrator,
                           feature_columns=tuple(columns), model_id=model_id,
                           trained_span=span,
                           metadata={"trained_at": trained_at,
                                     "importances": importances})
    return meta_model, metrics


def _calibration_curve(y_true: np.ndarray, prob: np.ndarray,
                       n_buckets: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_buckets + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if not mask.any():
            continue
        out.append({"bucket": [round(float(lo), 2), round(float(hi), 2)],
                    "mean_pred": round(float(prob[mask].mean()), 4),
                    "frac_pos": round(float(y_true[mask].mean()), 4),
                    "n": int(mask.sum())})
    return out


# --------------------------------------------------------------------------
# Artifact store: intel/models/{id}/
# --------------------------------------------------------------------------

def save_model(model: MetaModel, metrics: dict, root: Path) -> Path:
    """root is the intel dir (the PIT root); artifacts live beside it.
    Atomic (tmp + replace, M18 audit): a crash mid-save must never leave a
    half-written artifact that load_model would trust."""
    target = Path(root) / MODELS_DIRNAME / model.model_id
    target.mkdir(parents=True, exist_ok=True)
    tmp = target / "model.pkl.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(target / "model.pkl")
    tmp_json = target / "metrics.json.tmp"
    tmp_json.write_text(json.dumps(metrics, indent=2))
    tmp_json.replace(target / "metrics.json")
    return target


def list_models(root: Path) -> list[str]:
    base = Path(root) / MODELS_DIRNAME
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir()
                  if p.is_dir() and (p / "model.pkl").exists())


def load_model(root: Path, model_id: str | None = None) -> MetaModel:
    """Load `model_id`, or the newest artifact (id sort = date sort)."""
    available = list_models(root)
    if not available:
        raise FileNotFoundError(f"no model artifacts under "
                                f"{Path(root) / MODELS_DIRNAME}")
    chosen = model_id or available[-1]
    if chosen not in available:
        raise FileNotFoundError(f"model {chosen!r} not found "
                                f"(have: {available})")
    with open(Path(root) / MODELS_DIRNAME / chosen / "model.pkl", "rb") as fh:
        return pickle.load(fh)  # noqa: S301 — our own app-private artifact


def load_metrics(root: Path, model_id: str) -> dict:
    path = Path(root) / MODELS_DIRNAME / model_id / "metrics.json"
    return json.loads(path.read_text())


# --------------------------------------------------------------------------
# Explainability graft + blend
# --------------------------------------------------------------------------

def ml_contribution(model: MetaModel, features_row: pd.Series | None,
                    prob: float, weight: float,
                    top_n: int = 5) -> Contribution:
    """The ML node for a card's Contribution tree. Children are GLOBAL
    importances annotated with this row's raw values — honest without SHAP
    (their points are 0; only the node's own points are real)."""
    importances = model.metadata.get("importances", {})
    total_importance = sum(importances.values()) or 1.0
    children = []
    for name, value in list(importances.items())[:top_n]:
        raw = None
        if features_row is not None and name in features_row:
            raw = float(features_row[name])
            if not np.isfinite(raw):
                raw = None
        children.append(Contribution(
            name=name, weight=value / total_importance, points=0.0, raw=raw))
    return Contribution(
        name="ml", weight=weight,
        points=weight * (prob * 100.0 - CENTER),
        normalized=prob, children=tuple(children))


def _scale(node: Contribution, factor: float) -> Contribution:
    return dataclasses.replace(
        node, weight=node.weight * factor, points=node.points * factor,
        children=tuple(_scale(child, factor) for child in node.children))


def blend_cards(cards: list[ScoreCard], probs: pd.Series, model: MetaModel,
                weight: float,
                features: pd.DataFrame | None = None) -> list[ScoreCard]:
    """total = 50 + (1-w)·(rules-50) + w·(ml-50), expressed in the tree so
    additivity stays EXACT. w=0 returns the cards untouched (identity)."""
    if weight <= 0:
        return cards
    out = []
    for card in cards:
        prob = probs.get(card.symbol)
        if prob is None or not np.isfinite(prob):
            out.append(card)                    # no ML read: rules stand alone
            continue
        row = (features.loc[card.symbol]
               if features is not None and card.symbol in features.index
               else None)
        node = ml_contribution(model, row, float(prob), weight)
        pillars = tuple(_scale(p, 1.0 - weight) for p in card.pillars) + (node,)
        unclipped = CENTER + sum(p.points for p in pillars)
        out.append(dataclasses.replace(
            card, pillars=pillars, total_unclipped=unclipped,
            total=float(np.clip(unclipped, 0.0, 100.0))))
    return out


def compare_models(root: Path, dataset: MLDataset,
                   champion_id: str | None = None,
                   challenger_id: str | None = None, *,
                   horizon_bars: int = DEFAULT_HORIZON_BARS) -> dict:
    """Champion/challenger report on the dataset's last purged holdout:
    default champion = oldest artifact, challenger = newest."""
    (_HGB, _perm, _Iso, brier_score_loss, roc_auc_score) = _sklearn()
    available = list_models(root)
    if len(available) < 2 and not (champion_id and challenger_id):
        raise ValueError(f"need two artifacts to compare (have {available})")
    champion_id = champion_id or available[0]
    challenger_id = challenger_id or available[-1]

    frame = dataset.frame
    dates = frame.index.get_level_values("as_of")
    holdout = purged_walk_forward(dates.unique(),
                                  n_splits=2, horizon_bars=horizon_bars)[-1]
    mask = dates.isin(holdout.val_dates)
    X = frame.loc[mask, list(dataset.feature_columns)].astype("float32")
    target_bin = int(np.nanmax(frame["label_bin"]))
    y = (frame.loc[mask, "label_bin"] == target_bin).to_numpy(dtype=int)

    report: dict = {"holdout": {"dates": [str(holdout.val_dates[0].date()),
                                          str(holdout.val_dates[-1].date())],
                                "rows": int(mask.sum())},
                    "models": {}}
    scores = {}
    for role, model_id in (("champion", champion_id),
                           ("challenger", challenger_id)):
        model = load_model(root, model_id)
        prob = model.predict_proba(X).to_numpy()
        auc = (float(roc_auc_score(y, prob))
               if len(np.unique(y)) > 1 else float("nan"))
        report["models"][role] = {
            "model_id": model_id, "auc": auc,
            "brier": float(brier_score_loss(y, np.clip(prob, 0, 1)))}
        scores[role] = auc
    report["winner"] = ("challenger"
                        if scores["challenger"] > scores["champion"]
                        else "champion")
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    import argparse

    from app.storage import APP_SUPPORT_DIR

    parser = argparse.ArgumentParser(
        prog="python -m app.intel.scoring.ml.model",
        description="Train, version, and compare the meta-model.")
    parser.add_argument("--dataset", required=True, type=Path,
                        help="an M13 CLI output dir (reads dataset.parquet)")
    parser.add_argument("--models-root", type=Path,
                        default=APP_SUPPORT_DIR / "intel")
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON_BARS)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    frame = pd.read_parquet(args.dataset / "dataset.parquet")
    feature_columns = tuple(c for c in frame.columns
                            if c not in LABEL_COLUMNS)
    dataset = MLDataset(frame=frame, feature_columns=feature_columns, card={})

    model, metrics = train_meta_model(
        dataset, n_splits=args.splits, horizon_bars=args.horizon,
        max_iter=args.max_iter, seed=args.seed)
    target = save_model(model, metrics, args.models_root)
    print(f"saved {model.model_id} -> {target}")
    print(json.dumps({k: metrics[k] for k in
                      ("holdout_auc", "holdout_brier_raw",
                       "holdout_brier_calibrated", "cv_folds")}, indent=2))

    if len(list_models(args.models_root)) >= 2:
        report = compare_models(args.models_root, dataset,
                                horizon_bars=args.horizon)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
