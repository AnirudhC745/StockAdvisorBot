# ADR 0009 — Milestone 9: News-intelligence pillar

**Date:** 2026-07-16 · **Status:** Accepted

## Design: fetch and featurize are different jobs

Engines never touch the network (D2), so the pillar splits:

- **`NewsEngine.compute()` is pure** over `SweepContext.news_signals` — a
  payload of analyzed signal dicts per symbol. 7 features: buy/sell counts
  (directional), the flagship **importance-weighted net flow with a 3-day
  half-life**, plus contextual count/max-importance/novelty/recency.
- **Payload builders** run orchestration-side:
  - `signals_from_history()` — FREE: reuses the signal records the app's
    News/Discover scans already persist. The watchlist is the covered set
    (the news tab scans all of it, so a watched symbol with no records is
    genuinely "scanned and quiet"). This is the IntelScoreWorker's default,
    preserving its zero-network promise.
  - `plan_news_fetch()` + `fetch_news_signals()` — the budgeted live path:
    watchlist first, then liquidity-ranked, RateBudget-gated, **stopping
    cleanly when tokens run out and RETURNING the unfetched tail** (stop,
    don't guess). Wired for tests and the M18 scheduled sweep; not yet the
    UI default.

## Coverage semantics (the acceptance rule, now structural)

Payload-present-with-empty-list = quiet (counts 0, net 0 — a real
observation). Payload-absent = uncovered → the whole pillar NaN → the
scorer renormalizes with a visible `skipped_pillars: ('news',)` stamp.
The sweep also gained a general rule: an engine returning an EMPTY frame
on a non-empty universe is recorded in `skipped_engines` ("no data
payload/coverage") — ran-but-silent is visible, never mysterious.

## Acceptance evidence

- Oracles: decay math exact (100-importance BUY 3 days old ⇒ net 0.5);
  opposing same-day stories cancel; fresh-small beats stale-big by the
  formula; novelty = coverage began ≤2 days ago; malformed timestamps
  dropped; quiet-vs-uncovered distinction tested at every layer (features,
  engine, sweep, cards).
- Planner: watchlist order first, then dollar-volume descending, deduped,
  capped. Fetcher: budget stop verified with FrozenClock (2 tokens ⇒ 2
  fetches, tail reported); one bad symbol can't kill a plan.
- **Real data:** payload from the user's actual state.json — 15 watchlist
  symbols covered, 4 with live signals (NVDA/PLTR/AAPL/MSFT). Full
  5,576-symbol sweep in 56.6 s (news featurization ~0 s), watched cards
  carry real news points, uncovered cards show the skip stamp. News
  features now persist to the PIT store — the honest news history for ML
  starts accruing from today.
- Suite 259 green; News/Discover tabs untouched (adapter-only, per plan).

## Notes

1. Cross-sectional z for news features normalizes over the COVERED cohort
   (15 symbols today) — coarse but honest; it sharpens as the live fetcher
   widens coverage in scheduled sweeps (M18).
2. `news_history` only records strong BUY/SELL signals (the news tab's
   dedup gate), so history-mode features under-count HOLD-grade chatter.
   The live fetch path sees everything the analyzer emits. Documented
   difference, not a bug.
