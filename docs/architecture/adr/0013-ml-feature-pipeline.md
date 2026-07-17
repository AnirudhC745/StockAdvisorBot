# ADR 0013 — Milestone 13: ML feature pipeline

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

`app/intel/scoring/ml/` (Phase A of ARCHITECTURE §13):

- **labels.py** — forward excess-return labels with honest mechanics:
  entry at the FIRST OPEN STRICTLY AFTER as_of, exit at the open
  `horizon` (default 21) sessions later, minus the benchmark's return
  over the same positional window on its own calendar. `bench_open` is
  required to be an OPEN series — closes would mismatch the entry.
  Rank-based per-date quantile bins (deterministic, tie-stable; qcut's
  degenerate-edge failures can't happen). The unlabelable recent tail is
  NaN → dropped AND counted, never guessed.
- **validate.py** — purged walk-forward splits (expanding window over the
  SAMPLED date grid, since label windows live on that grid, not calendar
  days): train ends `horizon + embargo` positions before each validation
  window; `embargo >= horizon` is enforced with a ValueError.
  `embargo_violations()` is the first-class leak detector: positional
  label-window overlap in EITHER direction; off-grid dates are errors.
- **dataset.py** — `build_dataset()`: PIT feature history (the real
  thing, `reconstructed=False`) + optional bar-derived reconstruction
  (`reconstructed=True`) + labels, on a (as_of, symbol) MultiIndex.
  Reconstruction runs ONLY engines whose requirement is exactly
  DAILY_BARS (technical/structure/trend_rs/volume_flow/patterns/macro) —
  payload pillars (news/fundamentals/earnings/insider/options) are never
  reconstructed because no honest history of their payloads exists. PIT
  beats reconstruction on date overlap. Context series (benchmark,
  sector ETFs) are truncated per reconstruction date — engines take the
  sweep's word that inputs are already as-of, so reconstruction must
  honor that contract itself (a test initially caught trend_rs seeing
  the future benchmark through reconstruction).
  Data card: rows/symbols/features/span, label balance, per-pillar
  coverage, reconstructed share, dropped-unlabeled count.
- **CLI** (`python -m app.intel.scoring.ml.dataset --out DIR ...`) —
  notebook-free: reads the real PIT + bar stores (paths overridable),
  optional `--reconstruct-days`, builds purged splits, runs the leak
  detector on its own output, writes dataset/train/val parquet +
  `data_card.json` with `leak_check: clean` and per-fold spans.

## Acceptance evidence

- Suite: **329 passed** (was 315). Key gates:
  - *t+1-open mechanics:* a +50% overnight gap ON t+1's open is NOT
    capturable by a signal dated t (label = 0, not 50).
  - *Constructed leak:* a train date adjacent to a validation date makes
    `embargo_violations` fire; a 50-bar-separated pair does not.
  - *Shuffled-label AUC:* real HistGradientBoosting on shuffled labels
    over purged folds → AUC in (0.35, 0.65) — the pipeline itself
    carries no leak.
  - *Reconstruction honesty:* reconstructed rows have NaN news columns
    even when PIT rows carry them; truncation-invariance of the
    reconstruction slicing itself.
  - *CLI end-to-end* against fixture stores → clean data card,
    chronologically disjoint train/val.
- scikit-learn stays an OPTIONAL extra (`pip install .[ml]`): dataset.py
  never imports it; only the AUC test does, behind `importorskip`.

## Trade-offs & caveats

- Labels are open-to-open without transaction costs — cost modeling
  belongs to the backtester (M15), not the label.
- sklearn 1.9 HGB quirk: its binner crashes on columns with one distinct
  value in the training fold; the AUC test drops constant columns before
  fitting (documented there; M14's model wrapper will do the same).
- Reconstruction cost is real (~every engine × every date): the CLI is
  offline tooling; nobody reconstructs inside the app.
- Excess return vs SPY only — sector-relative labels are a possible M14+
  refinement once the meta-model's residual analysis says it matters.
