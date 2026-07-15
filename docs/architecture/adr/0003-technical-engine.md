# ADR 0003 — Milestone 3: Technical (indicator) engine

**Date:** 2026-07-15 · **Status:** Accepted

## Context

Milestone 3 of [ROADMAP.md](../ROADMAP.md): extract the screener's vetted
metric math into the platform's first `FeatureEngine`, establishing the
template every subsequent pillar engine (M4–M12) copies.

## What was built

- `app/intel/features/base.py` — `FeatureSpec` (key, pillar, description,
  lookback, capability, direction), `SweepContext` (as_of + benchmark;
  grows additively), `FeatureFrame` (float32 df indexed by symbol +
  FailureRecords), `FeatureEngine` base.
- `app/intel/features/registry.py` — `@register_engine` (registers an
  INSTANCE per process; rejects cross-engine feature-key collisions at
  import time, since downstream joins put all pillars in one wide frame).
- `app/intel/features/ta.py` — every indicator primitive moved VERBATIM
  from `app/screener/indicators.py` plus `sma`/`rsi` from `app/data.py`.
  This is now the single home of indicator math in the codebase.
- `app/intel/features/technical.py` — `snapshot()` moved verbatim;
  `technical_score()`; a 79-entry `SPECS` table (every emitted column has a
  description, lookback, and scoring direction); `TechnicalEngine` with
  (a) memoization keyed by `(bars_fingerprint, benchmark_fingerprint)` and
  (b) an in-engine `ProcessPoolExecutor` engaged above 256 uncached
  symbols, with serial fallback on any pool failure.
- Shims: `app/screener/indicators.py` and `app/data.py::sma/rsi` re-export
  from intel — charts registry, custom-eval, backtester, strategies, and
  screener-chart all run the moved code through their original imports.

## Acceptance evidence

- **Golden equivalence:** 8 regime fixtures (trend up/down, sideways,
  40-bar IPO, gappy, flat-price, zero-volume days, penny) × 80 metrics were
  pinned from the PRE-move code (`tests/intel/features/golden/`, fixed end
  date so `ret_ytd` stays stable). Post-move, the legacy path reproduces
  them **exactly** (floats compared with `==`), and the engine frame
  matches within float32 precision.
- **Causality:** all 16 series primitives pass `assert_no_lookahead`
  (truncation invariance) — including Ichimoku, whose forward `shift(26)`
  senkou spans are past-referencing and therefore causal.
- **Perf:** 5,000 symbols × 560 bars in **14.6 s** cold (2.9 ms/symbol
  effective; single-thread baseline was 9.1 ms → 46 s, over budget).
- Full suite: 133 tests green; offscreen MainWindow OK.

## Decisions & deviations

1. **`ta.py` split out of `technical.py`** (layout refinement): primitives
   are consumed by the charts registry and the custom-indicator evaluator
   independently of the engine; separating pure series math from the
   engine keeps both import graphs honest.
2. **In-engine process pool now, not in M8.** The measured single-thread
   cost (9.1 ms/symbol) breaks the milestone's own 20 s budget, so the
   engine owns a pool; M8's orchestration can take ownership later
   (`max_workers=1` forces serial). Chunks of 64; spawn-safe module-level
   worker; pool failures degrade to serial, never to an error.
3. **Engine frame is numerics-only.** Legacy `ichimoku_cloud`
   (above/inside/below string) becomes `ichimoku_cloud_pos` (+1/0/−1);
   legacy `signal` (BUY/HOLD/SELL string) is dropped from the frame — it's
   a 1:1 threshold rendering of `score`, and rendering belongs to delivery.
   The legacy dict API keeps both, unchanged.
4. **RSI's `fillna(100)` quirk preserved.** All-NaN warm-up rows become
   100 by the vetted implementation's design; extraction is verbatim, not
   judgment. Flagged for a deliberate revisit when scoring calibration
   lands (M8) — changing it then will show up in goldens explicitly.
5. **Legacy chart-smoke timing budget widened 400→1200 ms** after a false
   alarm: the assertion ran seconds after the 5k perf sweep and failed on
   machine load, not on a regression (verified ~110 ms when quiet).
   Wall-clock gates in the default suite must tolerate load; strict perf
   budgets live behind the `perf` marker.

## Notes for next milestones

- M4–M7 copy this exact template: primitives (if new) into `ta.py`,
  engine + SPECS in one module, golden fixtures BEFORE any refactor,
  lookahead gate over every series function, perf marker with a budget.
- `snapshot()` internally recomputes ATR three times (atr/keltner/adx
  paths) — a known ~1.3× optimization opportunity deliberately NOT taken
  during a verbatim move; if sweep budgets tighten, do it as its own
  change with the goldens as the gate.
