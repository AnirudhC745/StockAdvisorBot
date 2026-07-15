# ADR 0006 — Milestone 6: Volume engine

**Date:** 2026-07-15 · **Status:** Accepted

## What was built

- New shared primitives in `intel/features/ta.py`: Chaikin
  `accumulation_distribution` and `chaikin_money_flow` (CLV-based; H==L
  bars contribute zero flow by standard convention). Chart-worthy classics,
  so they join the canon rather than hiding in the pillar.
- `app/intel/features/volume.py` — 9 features (engine key `volume_flow`;
  the bare `volume` column belongs to the technical pillar):
  - **Participation regime:** rel_volume 5d/20d vs 63d (a week / a month
    of elevated interest, immune to one-print spikes).
  - **Direction of size:** up_volume_share_20d (bounded 0..1 by
    construction — deliberately NOT an up/down ratio, which explodes on
    one-sided tapes), ad_line_slope_20d (A/D change scaled by window
    volume, ±100 bounds), cmf_20.
  - **Institutional footprints:** accumulation/distribution day counts
    (≥1.5× average volume, IBD-style).
  - **Breakout confirmation:** the latest 20d-high breakout within 10 bars
    → 1 (heavy volume) / 0 (volumeless, suspect) / NaN (none recent) —
    turns structure's "price moved" into "price moved with participation".
  - **Liquidity:** avg_dollar_volume_20d — the sizing number.

## Acceptance evidence

- Exact oracles: closes pinned to bar highs ⇒ CMF = +1.0 and A/D slope =
  +100.0 exactly (lows ⇒ −1/−100); 3:1 up:down volume alternation ⇒ up
  share 0.75; doji (H==L) tape ⇒ zero flow; constructed heavy-volume
  up/down days counted exactly; breakout confirm verified in all three
  states plus expiry after the 10-bar memory.
- Lookahead gate over all 8 series functions (incl. the two new ta
  primitives); zero-volume fixture produces no infinities.
- Perf: 5,000 symbols in **4.8 s**. Drift pin `volume_golden.parquet`.
- Full suite 193 green.

## Decisions

1. **Bounded formulations over ratios** wherever a denominator can hit
   zero (up-volume SHARE, not up/down ratio; A/D slope normalized by
   window volume). NaN-never-fabricate stays intact without inf leakage.
2. **Off-by-one caught by the oracle, in the TEST:** the breakout-confirm
   scenario placed the breakout 11 bars back against a 10-bar memory — the
   feature's expiry semantics were correct; the fixture moved. Oracles cut
   both ways, which is the point.
3. **Legacy chart smoke's timing check loosened to an order-of-magnitude
   guard (5 s)** after a second load-flake: a default-suite smoke may only
   catch pathological regressions; calibrated budgets live behind
   `pytest -m perf`. (Supersedes the 1200 ms figure in ADR 0003 §5.)
