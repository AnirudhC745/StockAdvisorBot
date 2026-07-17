# ADR 0015 — Milestone 15: Backtesting integration

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

- **Intel score-threshold strategy** (additive strategy id `intel`):
  scores land on their sweep dates, stay in force for
  `intel_max_stale_days` sessions (then go stale and can never trigger a
  fresh entry), and vote on edge-triggered TRANSITIONS through the
  hysteresis bounds (enter ≥ 80 crossing, exit ≤ 70 crossing) — the same
  semantics as the live SignalPolicy and the MA crossover. Attribution
  strings name the crossing score. Wired through config (params_key,
  describe_params, weights), signals, runner (loads real PIT history
  when the strategy is enabled; a missing history is a WARNING and the
  strategy simply never fires), and the Backtest tab's strategy list.
- **Score history** (`backtest/intel_scores.py`): PIT `scores/composite`
  partitions are the real thing and always win; pre-PIT dates can be
  RECONSTRUCTED (bar-derived pillars only, via the M13 reconstruction +
  the same CompositeScorer) with provenance the caller must surface —
  a reconstructed score tests the technical composite, not the full one.
- **Liquidity cost model** (`backtest/costs.py`): per-side bps by
  trailing 20-day average dollar volume, SHIFTED one session (today's
  volume is unknown at today's open — causality is a test). Buckets:
  ≥$50M → 5bps, ≥$5M → 15, ≥$0.5M → 40, below/unknown → 80 (unknown
  liquidity gets the most conservative bucket — flattery is fabrication).
  `cost_model="fixed"` (the default) routes to the legacy constant.
- **Walk-forward harness** (`backtest/walkforward.py`): the M13 purged
  splits re-used at the portfolio level — each fold trades only inside
  its validation window (indicators warm up on earlier bars via the
  engine's existing date_start semantics), capital resets per fold.

## Acceptance evidence

- Suite: **351 passed** (was 340), including every pre-existing legacy
  backtest smoke test unchanged — plus an explicit fixed-model fill test
  proving `entry = open × (1 + slippage_pct/100)` still holds exactly.
- Intel end-to-end: signal day 20 → next-open fill day 21, exit on the
  day-60 score drop → fill day 61, with intel attribution on the trade.
- No-look-ahead extended to score inputs: truncating bars AND scores
  after day D leaves every decision at/before D identical.
- Causality of the cost model: a day-50 volume spike does not affect
  day-50's own fill cost, and does affect day-51's.
- Walk-forward folds are chronologically disjoint; each result's daily
  curve stays inside its window.

## Trade-offs & caveats

- The runner loads PIT history only — reconstruction is deliberately NOT
  automatic (it is slow and changes what is being tested); it's offline
  tooling via `build_score_history(reconstruct_dates=…)`.
- Fold results reset capital for comparability; a compounding
  walk-forward equity curve is a UI/reporting choice deferred to M18.
- Cost buckets are honest approximations of US-equity trading costs, not
  calibrated to any broker; the bucket table is one constant.
- The intel strategy reads the composite score only; an `ml_shadow`
  score strategy is a natural M16+ follow-on once shadow history accrues.
