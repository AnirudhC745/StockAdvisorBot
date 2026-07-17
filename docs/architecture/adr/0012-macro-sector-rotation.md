# ADR 0012 — Milestone 12: Macro & sector-rotation pillar

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

- **`macro` engine** (7 features), cross-sectional by nature — ingredients
  computed once per sweep, broadcast to symbol rows:
  - *Sector rotation (SCORED):* sector-ETF 21/63-bar return minus SPY's,
    plus the cross-sector rotation rank (0..1) of their blend. Broadcast
    through `sector_by_symbol`; unknown sector = NaN, never a fake cohort.
    Scored (hib=True) because sector momentum is a real cross-sectional
    signal — symbols in rotating-in sectors deserve credit.
  - *Universe breadth (CONTEXTUAL):* % of the swept universe above its own
    50/200-day SMA — computed from the bars ALREADY in hand, zero new data
    cost. Thin-history symbols leave the denominator (not "below trend").
  - *Risk regime (CONTEXTUAL):* SPY trend state (+1 close>SMA50>SMA200,
    −1 inverted, 0 mixed) and 20-day realized vol (annualized %), from the
    benchmark series the sweep already carries.
  - Weather features are contextual because they are identical for every
    symbol on a given day — a cross-sectional z over a constant is
    meaningless (the winsorized-z scorer yields NaN there, correctly).
- **Engine-side PIT gate:** every series — benchmark, sector ETFs, symbol
  bars — is truncated to `as_of` INSIDE the engine (tz-normalized), so a
  historical sweep cannot see its future even if callers pass longer
  series. Truncation-invariance is a test.
- **Payload:** `SECTOR_ETFS` maps yfinance sector names → SPDR proxies
  (XLK/XLF/…/XLC). `fetch_sector_etf_payload()` makes ONE batched
  `fetch_bars` call behind a 12h TTL cache; missing ETFs are absent.
  `SweepContext.sector_etf_close` + sweep passthrough + worker wiring.
- 11 engines / 162 features. Pillar weight (macro 5.0) provisioned in M1.

## Acceptance evidence

- Suite: **315 passed** (was 303). Regime state machine on synthetic
  bull/bear/fresh-V regimes (the fresh-V fixture initially mislabeled a
  mature 150-bar recovery as "mixed" — the feature was right: close>50>200
  IS risk-on; fixture sharpened to a 30-bar V-bottom). Breadth golden,
  rotation-rank NaN rules, broadcast join, tz-aware handling, batched
  fetcher TTL, truncation invariance.
- Sweep end-to-end: macro pillar appears in score explanations
  (acceptance), PIT partition covers all N symbols.
- 5k perf sweep: 60.6s (< 75s budget) — the 5k-symbol breadth pass costs
  about a second.

## Trade-offs & caveats

- **FRED stays unbuilt** (roadmap: "optional and off by default"): the
  MACRO_SERIES capability seam exists, no provider advertises it, and the
  ProviderSet routing test uses it as the unrouted probe. Rates/credit
  series can slot in later without touching the engine contract.
- Sector ETF proxies embed SPDR's sector definitions, which drift from
  yfinance profile sectors occasionally (e.g. GOOGL: Communication
  Services in both — fine today). The map is a constant, one edit away.
- Breadth reflects the SWEPT universe, not "the market" — on a filtered
  sweep it is cohort breadth. Documented in the spec description.
- Regime/vol depend on `benchmark_close` being passed; a benchmark-less
  sweep gets NaN weather (visible in cards), never a guess.
