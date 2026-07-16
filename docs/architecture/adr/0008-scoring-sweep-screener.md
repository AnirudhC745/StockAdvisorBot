# ADR 0008 — Milestone 8: Composite scoring, sweep orchestration, Screener surfacing

**Date:** 2026-07-15 · **Status:** Accepted

## What was built

- **`intel/scoring/`** — `normalize.py` (winsorized cross-sectional z,
  NaN-preserving, degenerate-column-neutral; applied at scoring time so raw
  PIT history can never be corrupted by recalibration), `explain.py`
  (Contribution tree + ScoreCard: `total = 50 + 15 × composite_z`, additivity
  EXACT on the unclipped total — property-tested), `composite.py`
  (CompositeScorer: config pillar weights, per-symbol missing-pillar
  renormalization with skip stamps, contextual `hib=None` features never
  score, direction inversion tested).
- **`intel/decision/signals.py`** — SignalPolicy: hysteresis dead band +
  min-persistence streaks, pure and JSON-able states (the poller stores
  them in state.json like `last_strategy_state`).
- **`intel/orchestration/sweep.py`** — UniverseSweep: config-filtered
  registry engines → outer-joined wide frame → cards → PIT persistence
  (features per engine + composite scores; idempotent by day). A failing
  engine is skipped WITH a reason; sweeps never abort. SweepReport carries
  timings, memo stats, skips, failures.
- **`intel/features/builtin.py`** — the missing built-ins loader the sweep
  tests exposed: the registry was EMPTY in any process that didn't happen
  to import engine modules. Registry consumers now import builtin first.
- **Screener surfacing (additive):** `intel_score` column; 🧠 Intel button;
  auto-score after each scan (IntelScoreWorker — cached bars only, zero
  network); persisted-score merge at startup; the "why" bar under the stats
  line — one line of top drivers for the selected row, full contribution
  tree in its tooltip.
- **Poller (opt-in, default off):** `intel_alerts_enabled` + thresholds in
  settings; a cheap PIT read per poll, SignalPolicy over holdings/watchlist
  only, alerts through the existing history + macOS notification path.

## Deviations from the roadmap sheet

1. `orchestration/dag.py` and `parallel.py` NOT created: no engine declares
   a dependency yet (registry order is trivially topological) and engines
   parallelize internally. Empty ceremony modules are debt; they appear
   when an engine needs them.
2. Sweep memory is bounded-by-universe (~130 MB bars for 5.6k) rather than
   shard-streamed: cross-sectional features (sector relatives) need the
   whole universe per compute, and the engines' own process pools want
   large batches. Measured, acceptable, documented.
3. Intel alerts cover holdings/watchlist only in v1 — market-wide alerting
   can reuse the crossover sweep's cap pattern later. Settings-tab UI for
   the alert thresholds deferred (config keys exist and work).

## Acceptance evidence

- **Real universe:** 5,576 cached symbols swept in **59.1 s, zero
  failures** (technical 9.2, patterns 15.3, structure 7.2, trend_rs 4.9,
  volume 4.6 + scoring/persist) — inside the §12 three-minute budget. The
  top-ranked card decomposes into a coherent thesis (fresh 52w-high
  breakout, +257% 1y, steep clean slope, sector-leading RS, positive money
  flow). First real PIT partitions written — the ML history clock started.
- Synthetic: 200-symbol end-to-end (coverage, ranked cards, report, PIT
  round-trip, same-day idempotency); disabling an engine via config
  renormalizes with zero code changes; exploding engine skips-not-aborts;
  additivity property over random frames; SignalPolicy edge cases incl.
  JSON round-trip and no-data-is-not-an-exit; poller alert pass against a
  fake PIT (edge-trigger, watchlist gating, disabled = silent); offscreen
  Screener merge + explain bar. Full suite **247 green**; 5k synthetic full
  sweep 53.5 s (budget 75).

## Notes

- Pattern-pillar contributions are near-zero z-noise for most symbols
  (sparse event features) and spike when a real pattern fires — correct
  cross-sectional behavior, worth remembering when reading cards.
- Sector coverage on the user's cache is partial (2,437/5,576 profiles
  enriched) — uncovered symbols get NaN sector relatives and honest
  renormalization, and coverage improves as enrichment fills.
- Weights are the D6 conservative defaults; calibration is an M15
  (backtest) evidence question, not a hand-tuning one.
