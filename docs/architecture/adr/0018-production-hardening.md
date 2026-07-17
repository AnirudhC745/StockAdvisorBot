# ADR 0018 — Milestone 18: Production hardening (final)

**Date:** 2026-07-16 · **Status:** Accepted

## What was built

- **Headless CLI** (`python -m app.intel …`, lazy imports keep the
  layer-purity gate satisfied — no Qt anywhere near it):
  - `sweep` — scores the cached universe into the PIT store: free
    payloads always (scan-history news, cached profiles), network
    payloads (earnings/options/insider/sector ETFs, watchlist-planned,
    TTL-cached) unless `--offline`; loads the newest meta-model artifact
    for shadow scoring when present.
  - `score` — the latest persisted composite table with per-pillar
    attribution, or specific symbols.
  - `report` — the morning digest: top names, day-over-day movers, and
    the paper book's NEW proposals (edge-triggered — a quiet morning
    prints no proposals, by design). `--notify` posts a Notification
    Center summary via osascript (no-op off macOS).
- **Scheduling**: documented launchd template in `docs/OPERATIONS.md`
  (8:30 sweep + report with notifications, logs in /tmp). Deliberately
  NOT auto-installed — loading a LaunchAgent is the operator's call.
- **Crash-safety audit** (every store tmp-then-rename): state.json ✓,
  BarStore parquet ✓, PIT ✓, TTLCache ✓, paper book ✓ — and one FIX:
  meta-model artifacts (`model.pkl` + `metrics.json`) were written
  directly; now atomic, with a test asserting no tmp droppings.
- **Bug found by the audit**: the M13 dataset CLI's default bars root
  pointed at `…/bars` instead of the real `…/screener/bars` — fixed.
- **Docs**: `docs/OPERATIONS.md` (fresh-machine setup, CLI reference,
  schedule template, data-layout table with write discipline,
  troubleshooting). `ARCHITECTURE.md` updated to **AS BUILT** with the
  deviation ledger (dag/parallel never needed; FRED unbuilt by choice;
  iv_rank deferred; budgets re-tightened; categoricals unnecessary).

## Acceptance evidence

- Suite: **366 passed** — CLI end-to-end over fixture stores: offline
  sweep persists PIT partitions, score prints attribution, report prints
  the digest and proves proposals fire once then go quiet; empty-store
  paths fail with actionable messages, exit code 1.
- Unattended-run rehearsal = the CLI test IS the launchd command
  sequence (`sweep` then `report`) against isolated stores.
- Packaging: `pip install -e .` / `.[ml]` documented; pyproject has
  carried the dist metadata since M1.

## Platform state at close (M1–M18)

11 engines · 169 features (162 + labels/ml artifacts beside them) ·
composite scoring with exact-additive explanations · signal policy ·
PIT feature/score archive · ML dataset/model pipeline (shadow-mode) ·
intel backtest strategy + liquidity costs + walk-forward · paper risk
book with named constraints · 34.6s full 5k sweep · headless operation.

Standing next steps (post-roadmap, all optional): auto-accrue the paper
book from the scheduled report; SHAP upgrade for per-row ML attribution;
iv_rank once PIT IV history matures; LightGBM extra; FRED provider.
