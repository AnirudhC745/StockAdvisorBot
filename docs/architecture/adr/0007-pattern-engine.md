# ADR 0007 — Milestone 7: Pattern-recognition engine

**Date:** 2026-07-15 · **Status:** Accepted

## What was built

`app/intel/features/patterns.py` — 9 features, all vectorized OHLC logic:

- **Event patterns** (graded 0.6 base + 0.2 geometry + 0.2 volume = 1.0
  perfect specimen, then linear recency decay over 10 bars): bullish/
  bearish engulfing, hammer, shooting star, doji reversal, morning/evening
  star (3-bar). Every pattern is **context-gated** — a hammer requires a
  ≥2% five-bar decline measured on bars strictly BEFORE it; textbook shapes
  in the wrong context score 0.
- **State patterns** (current truth, undecayed): tight_flag (≥15% pole,
  ≤5% five-bar drift near the pole top, volume contraction) and
  near_high_tight (within 5% of the 52-week high inside a ≤10% box).
- **Warm-up is NaN, never 0** — "no pattern" is a claim an 8-bar IPO
  cannot make; validity masks propagate NaN until every ingredient window
  exists (tested explicitly).

## The perf gate caught a real bug

First cut: **25.6 s** for 5k symbols — over the 20 s budget. Cause:
`pattern_metrics` rebuilt the shared `_parts` ingredient dict (body/shadow
geometry, context returns, rolling averages) NINE times per symbol, once
per pattern. Fix: compute parts once and pass them in; replace
`concat().max(axis=1)` with `np.maximum` in the hot paths. Result:
**15.3 s** (3.06 ms/symbol), with the drift-pin golden passing UNCHANGED —
the pin is what proves an optimization is numerically inert, which is
exactly the workflow the M3 template intended.

## Acceptance evidence

- Constructed-bar oracles hit exact grades: perfect hammer = 1.0, decays
  to 0.7 at age 3, expires at age 10; textbook-no-bonus hammer = 0.6
  exactly; every context gate verified with wrong-context zeros; morning/
  evening star three-bar sequences incl. failed-recovery negatives; flag
  quality downgrades (0.8) when the drift loosens.
- Two test-fixture bugs caught by the features (not vice versa): a decay
  check that sliced past the end of its own tape, mirroring M6's
  off-by-one — oracles cut both ways.
- Lookahead gate over all 10 series functions; full suite 217 green.

## Notes

- Pattern efficacy is UNVALIDATED until the backtester consumes scores
  (M15); weights default conservative in M8. The pillar's job today is to
  be causal, graded, and explainable — profitability claims wait for
  evidence.
- With this, all five bar-derived pillars are live: **121 documented,
  causal, drift-pinned features**. Next: M8 composite scoring + the
  explanation tree, surfaced in the Screener.
