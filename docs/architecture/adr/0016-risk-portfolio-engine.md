# ADR 0016 — Milestone 16: Risk & portfolio engine

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

- **`RiskConfig`** (new config section, TOML-overlayable like every
  other): risk-per-trade %, ATR stop multiple, position/sector/exposure
  caps, pairwise-correlation cap, drawdown brake — all validated.
- **`decision/risk.py`** — pure functions:
  - `atr_position_size`: ATR-risk-parity — every position loses the same
    equity % if its stop hits; capped by the single-position share.
    FAILS CLOSED: no ATR (or a stop wider than the price) sizes to zero
    with a reason — unknown risk is risk.
  - `check_entry_constraints`: six named rules (max_positions,
    max_position_pct, max_gross_exposure_pct, max_sector_pct,
    max_pairwise_corr, drawdown_brake), each returning a
    `ConstraintVerdict {name, binding, detail-with-numbers}` — the
    acceptance rule that every binding constraint names itself is the
    data model, not a formatting habit. Correlation with missing return
    history fails closed, named.
- **`decision/portfolio.py`** — the paper book:
  - `PaperPortfolioStore` → `intel/paper_portfolio.json` (atomic
    tmp+replace). A SEPARATE file by construction: this module has no
    import of app.storage state I/O — nothing can write real holdings.
  - `propose_rebalance`: exits for held names below the hysteresis low;
    entries for scores above the high, strongest first, each sized and
    ruled on; blocked candidates surface as `action="blocked"` with the
    binding names in the reason. Later candidates see earlier accepted
    ones as committed exposure (no double-spending the caps).
  - `new_proposals`: edge-triggering with `last_strategy_state`
    semantics — a standing condition proposes once; lapse-and-refire
    proposes again.
  - `apply` + `record_snapshot`: paper fills and an idempotent-per-day
    equity history — the accruing track record.
- **Portfolio tab** gains a READ-ONLY "Intel paper portfolio" card
  (equity, cash, open paper positions); absent store = quiet hint.

## Acceptance evidence

- Suite: **362 passed** (was 351). Sizing oracles ($100k, 0.5% risk,
  2×$2-ATR → exactly 125 shares, stop $46); the equity cap clamps a
  low-ATR size before the risk budget; every one of the six constraints
  binds by name in a constructed scenario; correlation names the
  offending holding; drawdown brake quotes the drawdown %.
- Paper store writes only `paper_portfolio.json` (asserted); fills and
  snapshots round-trip; exit proposals appear when a held name's score
  releases; blocked proposals explain with ✗-marked verdicts.
- Edge-trigger proven: propose-once, silent repeat, re-propose after the
  condition lapses and refires.

## Trade-offs & caveats

- Proposals are advice; `apply` is opt-in paper execution. No automation
  runs it yet — wiring the poller to auto-accrue the paper book daily is
  deliberate M18 scope (it needs the production-hardening cadence work).
- Correlation is pairwise vs holdings (not a factor model) on 60d daily
  returns — honest for a 10-position book, not for a 100-position one.
- The tab card is read-only summary text, not a table; it grows a real
  view once the paper book has history worth browsing.
- ATR window (14) is a module constant, matching the charts' default.
