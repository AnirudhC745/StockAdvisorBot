# ADR 0011 — Milestone 11: Insider & options pillars

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

- **`intel.data.fetch.fetch_payload()`** — the M10 earnings-fetcher shape
  generalized once a third pillar needed it: read-through TTL cache, rate
  budget (cache hits free, misses spend tokens), cancel hook, and the
  house rule that a dead budget RETURNS the unfetched tail — partial
  coverage is honest coverage. `fetch_earnings_payload` is now a thin
  wrapper (golden-equivalent: its M10 tests pass unchanged), as are the
  two new fetchers.
- **Provider extensions:** `fetch_insider()` (Finnhub, `INSIDER`
  capability gated on the API key) normalizes insider-transaction FILINGS
  to `{"transactions": [{date, change, price, code, name}]}` newest-first;
  `fetch_options_chain()` (yfinance, `OPTIONS_CHAIN`) snapshots ONE near
  expiry — the first ≥7 days out, because sub-week chains are gamma noise
  — into `{expiry, days_to_expiry, calls[], puts[]}`. Base contract raises
  typed `DataUnavailable` for both, as always.
- **`insider` engine** (5 features): net open-market buy dollars,
  buy-dollar ratio, distinct-buyer breadth, cluster-buy flag (≥3 distinct
  buyers inside any 30-day span), and contextual seller count. Only P/S
  codes count toward dollars — awards/exercises/gifts (A/M/G/F) are
  compensation mechanics, not conviction. Selling is contextual, never
  scored (plans/taxes/diversification make it noise). PIT discipline: the
  engine re-filters transactions to `(as_of − 90d, as_of]` regardless of
  what the payload spans, so historical sweeps can't see the future.
- **`options` engine** (4 features, ALL contextual): put-OI share, ATM IV
  (call/put average nearest spot), ~5% OTM put-minus-call IV skew, total
  OI. Liquidity gate: a side with <4 valid strikes (OI>0, 1%<IV<500%)
  NaNs everything — 2-3 stale quotes are not a market read. **iv_rank is
  deliberately DEFERRED** until the PIT store accrues our own IV history;
  ranking against a fabricated history would violate the data contract.
- **App wiring:** IntelScoreWorker fetches both payloads watchlist-only
  (options 12h TTL, insider 24h TTL — chains stale twice a day, filings
  daily), insider only when a Finnhub key is configured. Sweep passes
  both through `SweepContext`; `builtin` now loads 10 engines / 155
  features. Pillar weights (insider 3.0, options 2.0) were provisioned in
  the M1 config and simply come alive.

## Acceptance evidence

- Suite: **303 passed** (was 279). New gates: insider dollar/cluster/PIT
  oracles, options chain-read oracles + illiquid-NaN rule, provider
  normalization/failure contracts, fetcher TTL+budget behavior for both
  pillars, sweep end-to-end with 30-symbol coverage on both payloads
  (uncovered symbols get skip stamps, PIT partitions written per engine).
- 5k perf sweep: 59.4s wall (< 75s budget) with both new engines
  registered (skipped as "no data payload/coverage" without payloads —
  the visible-skip acceptance rule).
- ProviderSet routing probe moved OPTIONS_CHAIN → MACRO_SERIES (the next
  still-unrouted capability), per the M10 note.

## Trade-offs & caveats

- Free-tier honesty: insider data is filings-delayed (days), options are
  chain snapshots (no flow). Both engines say so in their docstrings and
  spec descriptions; nothing pretends to be real-time.
- The options pillar contributes **zero score** today (every feature
  contextual) — it exists for the cards/explainability and to start
  accruing PIT IV history for the deferred iv_rank.
- Cluster detection is O(n²) worst-case over buy events per symbol —
  bounded by 90 days of filings (tiny n), not worth an interval tree.
- Insider dollar figures silently under-count when Finnhub omits
  transaction price (breadth features still count those rows) — absent
  price is not invented.
