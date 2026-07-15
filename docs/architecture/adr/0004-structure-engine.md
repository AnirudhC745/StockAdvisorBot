# ADR 0004 — Milestone 4: Market structure engine

**Date:** 2026-07-15 · **Status:** Accepted

## Context

First pillar engine BUILT on the M3 template rather than extracted into it
— the milestone that proves the template's ergonomics.

## What was built

- **Template hardening first:** the memo/pool/frame-assembly pipeline was
  lifted out of `TechnicalEngine` into `PerSymbolBarEngine`
  (`intel/features/base.py`). Subclasses now supply only `specs()`, a
  module-level picklable `chunk_fn()`, and an optional `ctx_payload()`
  (which participates in the memo key). TechnicalEngine shrank to ~15
  lines; the M3 goldens gated the refactor.
- `app/intel/features/structure.py` — 13 features, each spec carrying its
  economic rationale:
  - **Swings/S-R:** confirmed fractal pivots (k=3): swing_high/low price,
    distance to each (%), and swing_structure (+1 HH+HL / −1 LH+LL / 0).
  - **Compression:** strict Crabel NR7, inside_day, TR 5/20 compression
    ratio, base_days (consecutive closes within ±5% of SMA20).
  - **Gaps:** >±2% opening-gap counts over 20 bars (up/down separately).
  - **Freshness:** days since the 20-day high / low were set.

## The causality design (the point of this pillar)

A fractal swing high at bar *i* is only knowable at bar *i+k* — its right
shoulder must close first. `_pivot_marks` therefore identifies candidates
with a centered rolling extreme (which reads the future *inside its
window*) and then **shifts the mark by +k**, placing each pivot's level at
the first bar where its whole window is in the past. Every swing-derived
series is thus what a tape-replayer would actually have known, and the
truncation-invariance harness proves it mechanically for all 9 series
functions (the centered-rolling-without-shift bug is exactly the class of
error this gate exists to catch).

## A definitional bug the scenario oracles caught

NR7 was first written tie-tolerant (`tr <= rolling(7).min()`); on a
constant-range tape that flags EVERY bar as "narrowest of seven". The
hand-built oracle failed, and the definition was corrected to Crabel's
strict form (today's TR < min of the six prior). This is why the template
demands hand-constructed scenario fixtures per feature, not just
realistic-data smoke coverage.

## Acceptance evidence

- Scenario oracles: known zigzag peaks confirm at exactly bar *i+3* with
  the right level; HH+HL → +1 and LH+LL → −1; NR7/inside-day/base-streak/
  gap-count/days-since oracles all exact.
- Lookahead gate: all 9 series functions pass on the wiggly fixture.
- NaN degradation on 5-bar history; float32 frame; memoization verified.
- Drift pin: engine output on the 8-case M3 fixture bank pinned to
  `structure_golden.parquet`.
- Perf: 5,000 symbols in **8.7 s** (1.75 ms/symbol effective; budget 20 s).
- Full suite: 155 tests green.

## Notes

- `days_since_extreme` uses `rolling.apply` (Python-level) — the engine's
  slowest feature but still comfortably in budget; vectorize only if M17
  profiling says so.
- Swing parameters (k=3, ±2% gaps, ±5% base band) are named constants,
  promotable to `EnginesConfig` when someone actually needs to tune them.
