# ADR 0014 — Milestone 14: Meta-model

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

`app/intel/scoring/ml/model.py` (Phase B of ARCHITECTURE §13):

- **Training** (`train_meta_model`): HistGradientBoostingClassifier on
  the M13 dataset, binary target = top label quantile vs rest, purged
  walk-forward CV. Fold models produce out-of-fold predictions — the CV
  AUCs and the isotonic calibrator's honest input. The FINAL classifier
  trains on the last fold's window and is judged on that fold's untouched
  validation slice (the holdout). Constant-in-train columns are dropped
  (sklearn's binner crash, documented in ADR 0013). Importances =
  permutation on the holdout (SHAP optional later, per §13).
- **Artifacts:** `intel/models/{id}/` with `model.pkl` (our own
  app-private pickle) + `metrics.json` (CV folds, holdout AUC, raw vs
  calibrated Brier, calibration curve, importances, train span, params).
  `save/load/list/load_metrics`; newest-by-id is the default load.
- **Explainability graft:** `ml_contribution()` builds the `ml` node for
  the SAME Contribution tree the rule scorer uses — its points are
  `w·(100·prob − 50)`, its children are the model's GLOBAL permutation
  importances annotated with the row's raw values and **zero points**:
  without SHAP there is no per-row attribution, and we do not fabricate
  one. `blend_cards()` rescales rule pillars by (1−w) and appends the ml
  node, so `total = 50 + Σ points` stays EXACT; `w=0` is the identity
  (returns the very same list); symbols without an ML read keep their
  pure rule score.
- **Sweep integration:** `UniverseSweep(ml_model=…)` scores every sweep
  in SHADOW — `scores/ml_shadow` PIT partitions (ml_prob, ml_score)
  beside the composite, report stamped with `ml_model_id` — and blends
  user-facing cards ONLY when `scoring.ml_blend_weight > 0` (the config
  knob provisioned in M1, default 0, per D6: rules first, ML second).
  Shadow failures never sink a sweep. IntelScoreWorker loads the newest
  artifact if one exists; no artifact → rules only, silently.
- **Champion/challenger:** `compare_models()` evaluates two artifacts on
  the dataset's last purged holdout (AUC + Brier) and names a winner.
  CLI (`python -m app.intel.scoring.ml.model --dataset DIR`) trains,
  versions, prints metrics, and auto-compares when ≥2 artifacts exist.

## Acceptance evidence

- Suite: **340 passed** (was 329). Key gates:
  - *Planted signal:* a synthetic `alpha` feature driving the label is
    found (holdout AUC > 0.75) and permutation-ranked first; calibration
    never materially worsens Brier.
  - *w=0 identity:* sweep cards with a model attached are byte-identical
    to a model-less sweep (ROADMAP: "blended mode changes scores only
    when explicitly enabled"), while `ml_shadow` partitions land in PIT.
  - *w=0.3:* totals move, every card gains an `ml` node, additivity
    holds exactly, and `.explain()` renders it through the same tree.
  - *Round-trip:* saved artifacts reload to identical predictions;
    missing feature columns become NaN (HGB-native), extras ignored.
  - *Champion/challenger:* two artifacts (different seed/iterations)
    produce a populated report with a winner.

## Trade-offs & caveats

- **Promotion is manual by design:** the worker loads the NEWEST
  artifact; there is no auto-promotion. Blending stays off until the
  user raises `ml_blend_weight` in intel.toml — a deliberate two-key
  launch (artifact exists AND config enables).
- Global-importance children are weaker explanations than rule-feature
  contributions; SHAP (optional extra) can upgrade them later without
  changing the tree shape.
- The isotonic calibrator is fit on pooled OOF predictions across folds
  (standard, but folds differ in regime mix); recalibration cadence is a
  production-hardening (M18) question.
- LightGBM optional-extra path is deferred until HGB proves limiting —
  the wrapper hides the estimator, so it's a constructor swap.
