# ADR 0005 — Milestone 5: Trend & relative-strength engine

**Date:** 2026-07-15 · **Status:** Accepted

## Context

Third pillar. The technical engine measures WHERE price is; this one
measures HOW WELL it trends and AGAINST WHOM — plus the platform's first
cross-sectional features, which forced a deliberate template extension.

## What was built

- **Template extensions** (`intel/features/base.py`):
  - `SweepContext.sector_by_symbol` — sector map from cached profiles;
    absent/None symbols are the explicit *unknown bucket*.
  - `PerSymbolBarEngine.post_process(df, ctx)` — a cross-sectional hook
    running on EVERY compute, before spec-reindexing, so chunk rows may
    carry private `_`-prefixed working columns that the hook consumes and
    the reindex then drops. Critically it sits OUTSIDE the per-symbol memo:
    a changed sector map can never be served stale from cache (tested).
- `app/intel/features/trend_rs.py` — 11 features:
  - **Trend quality:** R² + annualized slope of rolling OLS on log-price
    (63/126 bars). Vectorized via the shift-invariance of covariance —
    rolling cov/corr against a global position ramp equals the within-
    window fit, so pandas does all the work; no per-window Python.
  - **MA alignment:** share of close>EMA20>EMA50>EMA100>EMA200 in order.
  - **Relative strength:** 1m/6m excess return vs benchmark (benchmark
    forward-filled onto the symbol's calendar — past values only), and RS
    momentum (change of 1m excess over the prior non-overlapping window).
  - **Persistence:** up-day ratio over 63 bars.
  - **Sector relatives (cross-sectional):** 1m/3m return minus own-sector
    cohort MEDIAN, cohort ≥ 3 peers required; unknown sector ⇒ NaN — never
    faked against a meaningless bucket.

## Acceptance evidence

- Oracles: perfect exponential tape ⇒ R² = 1.0 and slope exact to 1e-6 of
  the analytic value; clean DOWNtrend also R² = 1.0 (cleanliness ≠
  direction); noise < 0.2; alignment 1.0/0.0 at the extremes; RS vs a flat
  benchmark equals own return; constant-slope tape ⇒ RS acceleration
  exactly 0; sector medians verified against hand-built cohorts, thin
  cohorts and unknown sectors NaN.
- Memo interplay: same bars + different sector map ⇒ per-symbol rows hit
  the memo, sector columns still recompute (the test that justifies the
  hook's placement).
- Lookahead gate over all 5 series functions.
- Perf: 5,000 symbols in **4.6 s** (0.93 ms/symbol — fully vectorized).
- Drift pin `trend_rs_golden.parquet`; full suite 172 green.

## Decisions

1. **Sector benchmark = universe cohort median, not sector ETFs.** Zero
   extra data cost, works for every sector, robust to outliers; ETF-based
   RS can arrive with the macro engine (M12) as a separate feature.
2. **Cross-sectional percentile RANKS deliberately deferred to
   scoring/normalize (M8)** — engines emit raw values; ranking is a
   scoring-time, whole-universe concern (D6).
3. `flat_price` R² is NaN by construction (zero variance ⇒ corr undefined)
   — correct degradation, pinned in the golden.
