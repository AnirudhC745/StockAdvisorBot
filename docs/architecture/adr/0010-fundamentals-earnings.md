# ADR 0010 — Milestone 10: Fundamentals & earnings pillars

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

- **Provider extensions:** `PROFILE_FIELDS` += revenue/earnings growth
  (additive — legacy snapshot/filters unaffected; cached profiles fetched
  pre-M10 lack them until their 3-day TTL refresh). New
  `fetch_earnings()` on the provider contract; yfinance implements it
  (earnings-dates frame → `{next_report, surprises[]}`) and now advertises
  `EARNINGS`. Base still raises typed `DataUnavailable` for the ungated.
- **`fundamentals` engine** (14 features): valuation as *yields*
  (earnings/sales/FCF — orientation-uniform, and a negative P/E is NaN
  because a loss-maker is not "cheap"), margin/ROE/debt quality, YoY
  growth, contextual ownership/short-interest, plus 4 sector-relative
  features (vs cohort median, ≥3 peers, unknown sector = NaN). Payload =
  the screener's own profile cache through a **7-day staleness gate** —
  fossil ratios are not coverage.
- **`earnings` engine** (4 features): days-to-report (contextual),
  last surprise %, consecutive-beat streak, and the signed PEAD window
  (±1 inside 14 days of a ≥|2%| surprise). Payload via
  `fetch_earnings_payload()` — read-through 24h TTL cache + rate budget;
  when the budget dies the unfetched tail is returned, never guessed.
- **App wiring:** IntelScoreWorker passes fundamentals (free, from cache)
  and earnings (watchlist-only plan, TTL-cached — a handful of calls once
  a day, zero on re-runs). Sweep passes both payloads through; engines
  registered in `builtin` (8 total).

## Acceptance evidence

- **Coverage: 1500/1500 (100%) of the top-1500 by dollar volume** have
  fresh profiles on the real cache (target ≥80%) — the enrichment
  worker's liquidity-first ordering is exactly why.
- Oracles: yields exact; loss-maker NaN; staleness gate drops stale/
  failed/unknown; sector medians on constructed cohorts; surprise-streak
  stops at the first miss; PEAD verified in all four states (fresh beat /
  fresh miss / noise-band / expired); TTL fetcher proves zero provider
  calls on same-day re-runs and budget-stop with returned tail.
- End-to-end sweep fixture now exercises all 8 engines: uncovered symbols
  carry `earnings` in `skipped_pillars` while `fundamentals` (full
  coverage) does not. Suite **279 green**.

## Decisions

1. **Fundamentals v1 = profile ratios, not statements.** The profile cache
   is already maintained, already TTL'd, and covers the liquid universe at
   100%; statement time-series (margin trends) are a later refinement.
   The `FUNDAMENTALS` capability flag stays unadvertised until statement
   fetchers exist — capabilities never promise more than implemented.
2. **Earnings coverage is deliberately narrow (watchlist)** in-app until
   scheduled sweeps (M18) can afford liquidity-ranked breadth; the planner
   and budget machinery already support widening by config.
3. Milestone interrupted mid-flight by a ~6-attempt tool-infrastructure
   outage (write-safety classifier unavailable); resumed cleanly from a
   consistent additive tree — strangler discipline meant nothing was ever
   half-broken.
