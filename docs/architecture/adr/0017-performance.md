# ADR 0017 — Milestone 17: Performance optimization

**Date:** 2026-07-16 · **Status:** Accepted

## Method (measure → fix → re-measure)

New harness: `tools/profile_sweep.py` — deterministic synthetic universe
(same seed as the perf gate), full-sweep or single-engine runs, SweepReport
timing breakdown, optional cProfile top-N. Profiling a 1k-symbol sweep
found the wall time was NOT where the engine timings said:

1. **Process-pool lifecycle, not compute** (~10s of 12.4s "engine time"):
   every PerSymbolBarEngine ran `with ProcessPoolExecutor(...)` — on
   macOS (spawn) that paid worker startup + teardown once per engine per
   sweep, five times over.
2. **Per-symbol pandas `.loc` in the scorer** (~3s/1k → ~15s/5k):
   `_score_symbol` did row-label indexing per pillar per symbol.

## Fixes

- **Shared process pool** (`features/base.py`): one lazily-created
  `ProcessPoolExecutor` reused across engines AND sweeps; replaced on
  `BrokenProcessPool` (then serial fallback for that batch); recreated if
  the worker count changes. Engines no longer own pool lifecycle.
- **Vectorized scorer hot path** (`scoring/composite.py`): both frames
  hoisted to positional numpy once per sweep; the per-symbol loop reads
  array slices and builds the same Contribution tree. Additivity is
  structurally unchanged (same per-feature points formula); all M8
  scoring/integration property tests pass untouched.

## Before / after (same machine, same seeds)

| metric                        | before | after |
|-------------------------------|--------|-------|
| 5k full sweep (perf gate)     | 60.6s  | **34.6s** |
| — technical                   | 14.6s  | 7.9s  |
| — structure                   | 8.7s   | 5.8s  |
| — patterns                    | 15.3s  | 12.5s |
| — trend_rs / volume           | 4.6/4.8s | 3.5/3.3s |
| 1k scoring+join overhead      | 3.06s  | 0.24s |
| full test suite               | ~85s   | ~79s  |

Budget renegotiated per the roadmap's acceptance clause: the 5k gate
drops **75s → 50s** (measured 34.6s + ~40% headroom for slower machines
and payload-bearing sweeps).

## Audits & non-actions

- float32 audit: engine frames, wide join, and PIT payloads are already
  float32 end-to-end (dtype-asserted in every engine's contract test);
  no categorical candidates exist in the numeric feature frame.
- `bars_fingerprint` hashing did not rank in the profile top — left
  alone (micro-optimizing unranked code is how regressions happen).
- `patterns` (12.5s) is now the heaviest engine but is genuinely
  compute-bound in workers after its M7 optimization; further gains
  would need algorithmic change, not plumbing — deferred until it hurts.

## Trade-offs & caveats

- A module-level pool means workers persist between sweeps (~idle
  memory); acceptable on a desktop, and `_discard_pool()` exists for
  embedders that want teardown.
- Pool sharing changes failure isolation slightly: a poisoned pool is
  discarded and the batch reruns serially — same result contract as the
  old per-engine fallback.
