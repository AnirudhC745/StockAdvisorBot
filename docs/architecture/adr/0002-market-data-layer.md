# ADR 0002 — Milestone 2: Market data layer

**Date:** 2026-07-15 · **Status:** Accepted

## Context

Milestone 2 of [ROADMAP.md](../ROADMAP.md): one provider chokepoint with
capability flags and rate budgets; BarStore with pickle→Parquet migration
preserving the screener's freshness semantics; raw TTL cache; the
PointInTimeStore; UniverseService.

## What was built

- `app/intel/data/providers/`: `base.py` (MarketDataProvider with
  raising-by-default methods, Capability gating, ProviderSet routing,
  PROFILE_FIELDS moved here as single source of truth), `yfinance_provider.py`
  (vetted fetch logic **moved** from `app/screener/providers.py` — identical
  code incl. the flat-vs-multiindex and dividend-yield quirks),
  `finnhub_provider.py` (NEWS capability, lazy wrap of `app/news_data`;
  capability collapses to NONE without an API key), `budget.py` (RateBudget
  token bucket + CircuitBreaker, both clock-injected and non-blocking).
- `app/intel/data/bars.py`: BarStore — 32-shard scheme preserved; one
  self-contained Parquet file per shard (long form, per-symbol metadata in
  the Parquet schema, timestamps as UTC int64 ns + original unit/tz).
  **Lazy migration:** loads read legacy pickles when no Parquet exists;
  every save writes Parquet atomically then retires the pickle — one full
  scan completes the migration. `FreshnessPolicy` = extracted `_stale_split`.
- `app/intel/data/cache.py`: TTLCache (memory + optional disk; TTL decided
  at read time) and `bars_fingerprint()` — the D7 memoization key.
- `app/intel/data/pit.py`: PointInTimeStore — `dataset/as_of=DATE/key.parquet`,
  idempotent-by-day, immutable-across-days, as-of reads, long-frame history,
  deliberate-only retention.
- `app/intel/data/universe.py`: UniverseService (lazy wrap of the legacy
  loader; injectable for tests).
- Legacy shims: `app/screener/providers.py` re-exports intel (surface
  unchanged: DataProvider/YFinanceProvider/PROFILE_FIELDS/get_provider);
  `app/screener/store.py` bar functions delegate to a BarStore rooted at the
  existing BARS_DIR; `scanner._stale_split` delegates to FreshnessPolicy.
  **scanner.py's scan loop, tabs, and the poller are otherwise untouched.**

## Acceptance evidence

- `tests/intel/data/test_scan_equivalence.py`: the same synthetic universe
  scanned via (1) legacy pickle shards, (2) migrated Parquet shards, and
  (3) a cold start through a fake provider produces **identical snapshots**
  (`assert_frame_equal`), with zero provider calls on warm caches, pickles
  retired and Parquet present after migration. `stream_universe_bars` (the
  market-wide alert sweep) verified through the same store.
- Perf marker: a 175-symbol × 560-bar Parquet shard loads in well under 1 s
  (comfortably inside the pickle baseline's order of magnitude).
- Full suite 105 tests green, including all legacy Qt smokes; offscreen
  MainWindow construct/close OK. Layer-purity gate now also covers
  `intel.data` (yfinance/pyarrow in-graph, still no Qt).

## Decisions & deviations

1. **Timestamps stored as UTC int64 nanoseconds + original unit + tz.**
   Found the hard way: pandas ≥ 2 indexes carry s/ms/us/ns resolutions and
   `.asi8` is unit-dependent — a naive ns assumption silently produced
   1970-era dates whose only visible symptom was a wrong `ret_ytd_pct`
   (calendar-dependent metrics are the canary; window-based ones don't care).
   The store now normalizes on write and restores the exact unit on read.
2. **Index `freq` is NOT preserved** across the Parquet round-trip. It's
   pandas-inferred metadata, not bar data; real fetched frames carry
   freq=None anyway. Tests compare with `check_freq=False`.
3. **Per-shard long-form Parquet over per-symbol files**: one file read per
   shard (~175 symbols) keeps warm-scan IO at pickle-order speed; per-symbol
   files would mean ~5.6k small reads per pass.
4. **Snapshot/profiles stay pickle** for now — they are single-writer caches
   whose format migration buys nothing until the snapshot becomes a feature-
   store view (Milestone 8).
5. **Capabilities advertise only what's implemented** (yfinance: bars +
   profiles; finnhub: news-with-key). FUNDAMENTALS/EARNINGS/OPTIONS_CHAIN/
   INSIDER get added with their fetchers in M10–M11, never before.
6. New dependency: `pyarrow` (requirements.txt + pyproject).

## Consequences / notes for the next milestones

- First real user scan after this lands will lazily migrate all 32 shards
  (pickles retired shard-by-shard, atomically). `clear_all()` handles both
  formats.
- `bars_fingerprint()` is ready to key M3's technical-engine memoization.
- The PIT store is live but empty; it starts accruing history the day the
  first sweep (M8) runs — the sooner M3–M8 land, the sooner ML history exists.
