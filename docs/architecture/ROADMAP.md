# Stonks Market Intelligence Platform — Roadmap

**Status:** PROPOSED (awaiting approval — implementation starts only after sign-off)
**Rules of engagement:** one milestone at a time, in order; a milestone is
done only when its acceptance criteria pass; every milestone leaves
`./run.sh` working and the full test suite green; no milestone may break a
public interface from a previous one without an ADR.

Progress tracking: each milestone gets a short ADR in `docs/architecture/adr/`
recording deviations discovered during implementation.

---

## Milestone map

| # | Title | Builds on | Headline deliverable |
|---|---|---|---|
| 1 | Core architecture | — | `app/intel/core`, `tests/`, `pyproject.toml`, layer-purity gate |
| 2 | Market data layer | 1 | Unified providers, BarStore (Parquet), PIT store, rate budgets |
| 3 | Indicator (technical) engine | 2 | Extracted vetted metrics behind `FeatureEngine`, equivalence-tested |
| 4 | Market structure engine | 3 | Swings, S/R, breakouts, compression |
| 5 | Trend & relative-strength engine | 3 | Multi-horizon trend, RS vs SPY/sector |
| 6 | Volume engine | 3 | Relative volume, A/D, liquidity |
| 7 | Pattern recognition | 3 | Vectorized OHLC patterns w/ confidence |
| 8 | Technical scoring engine | 4–7 | Composite score + contribution tree, in the Screener |
| 9 | News intelligence engine | 8 | News pillar over existing engine, PIT news features |
| 10 | Fundamental & earnings engine | 8 | Sector-relative valuation, surprises |
| 11 | Insider & options engines | 8 | Capability-gated pillars from free data |
| 12 | Macro & sector-rotation engine | 8 | Breadth, regime, rotation rank |
| 13 | ML feature pipeline | 8+ (ideally 9–12 accruing PIT history) | Leak-proof training datasets |
| 14 | Meta-model | 13 | Calibrated blend, shadow mode, SHAP-to-tree |
| 15 | Backtesting integration | 8 (13 for ML replay) | Score-threshold strategies in `app/backtest` |
| 16 | Risk & portfolio engine | 8, 15 | Sizing, exposure limits, paper portfolio |
| 17 | Performance optimization | any | Profiling harness, budget enforcement, tuning |
| 18 | Production hardening | all | Headless CLI, scheduled sweeps, packaging, docs |

Dependency shape: 1 → 2 → 3 → {4,5,6,7} → 8 → {9,10,11,12} → 13 → 14;
15/16 hang off 8; 17/18 close.

---

## Milestone 1 — Core architecture  *(fully specified; ready to implement on approval)*

**Objectives**
1. Create the `app/intel/` package skeleton with the five core modules
   (config, types, errors, logging, registry, clock) exactly per
   ARCHITECTURE.md §7.
2. Create a real `tests/` tree with pytest wired, fixtures for synthetic
   bars and temp stores, and **migrate the existing scratchpad smoke tests**
   into `tests/legacy/` (they currently live outside the repo — that's how a
   test once corrupted the real `state.json`).
3. Add `pyproject.toml` (project metadata, pytest config, `perf` marker,
   optional-dependency extras stubs: `ml`, `macro`).
4. Layer-purity gate: a test that imports every `app.intel` module headless
   and asserts no `PySide6`/`pyqtgraph` in `sys.modules`.
5. Establish git hygiene: commit per logical change from here on (repo
   currently has a single "First Checkin" commit).

**Files created**
```
app/intel/__init__.py            core/{__init__,config,types,errors,logging,registry,clock}.py
tests/conftest.py                tests/intel/core/test_{config,errors,registry,logging,clock}.py
tests/intel/test_layer_purity.py tests/harness/__init__.py  tests/harness/lookahead.py
tests/legacy/…(migrated smoke tests, state-isolated)        pyproject.toml
docs/architecture/adr/0001-core-architecture.md
```

**Files modified:** none in `app/` outside `intel/` (hard requirement — M1 is
purely additive).

**Public interfaces introduced:** `IntelConfig`, `load_config()`, `Pillar`,
`Capability`, `Timeframe`, `IntelError` hierarchy, `FailureRecord`,
`Registry[T]`, `get_logger`/`bind_run`/`log_timed`, `Clock`/`SystemClock`/
`FrozenClock`, `assert_no_lookahead(compute_fn, bars)` harness.

**Tests**
- Config: defaults load; TOML overlay merges; invalid values raise
  `ConfigError` listing *all* violations; frozen (mutation raises).
- Registry: register/resolve/duplicate-key error/iteration order stability.
- Logging: run_id binding via ContextVar; `log_timed` records durations.
- Clock: FrozenClock determinism (this is what makes PIT tests possible).
- Lookahead harness: self-test — a deliberately leaky function is caught, a
  causal one passes.
- Layer purity (as above). Legacy smoke tests pass under `tests/legacy`.

**Acceptance criteria**
- `./venv/bin/python -m pytest` green from a fresh checkout; no network, no
  writes outside tmp dirs (enforced by a conftest fixture that monkeypatches
  `app.storage.STATE_FILE` for every test — the lesson from the state.json
  incident becomes infrastructure).
- `./run.sh` behavior byte-identical (nothing imports `intel` yet).
- `pip install -e .` works.

---

## Milestone 2 — Market data layer

**Objectives:** one provider chokepoint with capability flags and rate
budgets; BarStore with pickle→Parquet migration preserving the screener's
freshness semantics; raw TTL cache; PointInTimeStore; UniverseService wrap.

**Files created:** `intel/data/{providers/{base,yfinance_provider,finnhub_provider,budget},bars,cache,pit,universe}.py`, contract-test fixtures under `tests/intel/data/fixtures/` (recorded responses; no live network in tests).
**Files modified:** `app/screener/store.py` + `scanner.py` (delegate bar IO to BarStore behind unchanged function signatures), `app/screener/providers.py` (re-export shim over the new adapter).
**Public interfaces:** `MarketDataProvider`, `Capability`, `BarStore`, `FreshnessPolicy`, `PointInTimeStore`, `RateBudget`, `CircuitBreaker`, `fingerprint()`.
**Tests:** provider contract suite (bars shape, tz normalization to the app's convention, missing-symbol → absent not fabricated); BarStore migration (pickle in → parquet out, identical frames); freshness/gap-topup semantics ported from scanner behavior; PIT append/as-of/idempotent-same-day; budget/circuit-breaker unit tests with FrozenClock.
**Acceptance:** full screener scan produces a snapshot **equal** (column-wise, NaN-aware) to pre-migration on the same cached bars; scan wall-time within 10% of baseline; cold-start migration path exercised in a temp dir.

## Milestone 3 — Indicator (technical) engine

**Objectives:** extract `screener/indicators.py` math into
`intel/features/technical.py` as the first `FeatureEngine`; introduce
`FeatureSpec/FeatureFrame`, engine registry, memoization; apply the lookahead
harness to every feature.
**Files created:** `intel/features/{base,registry,technical}.py`, golden CSV fixtures.
**Files modified:** `app/screener/indicators.py` (`snapshot()` delegates; column names preserved).
**Public interfaces:** `FeatureEngine`, `FeatureSpec`, `FeatureFrame`, `@register_engine`.
**Tests:** golden equivalence (new engine == legacy snapshot on fixtures, NaN-aware exact); `assert_no_lookahead` over every spec; memoization hit/miss on fingerprint change; float32 dtype check.
**Acceptance:** screener output unchanged; technical engine ≤ 20 s for 5k synthetic symbols (perf marker); every feature has a spec with description + lookback.

## Milestones 4–7 — Structure, Trend/RS, Volume, Patterns engines

Same template per engine (one milestone each):
**Files created:** `intel/features/{structure|trend_rs|volume|patterns}.py` + tests + golden fixtures.
**Files modified:** none outside `intel` (new pillars aren't consumed until M8).
**Tests:** hand-constructed scenario fixtures (e.g. a synthetic series with a
known swing-low at index k, a known NR7 day, a known RS leader), lookahead
harness, perf budget per engine.
**Acceptance:** documented feature list with economic rationale per feature;
all features NaN-degrade on short history; budgets met. Trend/RS additionally:
sector mapping sourced from cached profiles with explicit `unknown` bucket.

## Milestone 8 — Technical scoring engine

**Objectives:** cross-sectional normalization; composite scorer; contribution
tree; persist score cards to PIT store; surface in UI — Screener gains
`intel_score` column + an expandable "why" panel; alerts can consume scores.
**Files created:** `intel/scoring/{composite,normalize,explain}.py`, `intel/orchestration/{sweep,dag,parallel}.py`, `intel/decision/signals.py`.
**Files modified:** `app/ui/screener_tab.py` (+score column & explain panel — additive), `app/poller.py` (optional score-threshold alert wired through existing edge-trigger machinery), `app/storage.py` (new settings keys, additive).
**Public interfaces:** `CompositeScorer`, `ScoreCard`, `Contribution`, `UniverseSweep`, `SweepReport`, `SignalPolicy`, `TradeIdea`.
**Tests:** contributions sum exactly to total (property test); missing-pillar renormalization stamps cards; hysteresis + persistence edge-trigger unit tests; end-to-end sweep on FakeProvider universe of 200 synthetic symbols; report contents.
**Acceptance:** full sweep on the real cached universe completes within budget with flat memory; a ranked, explained top-N list renders in the Screener; toggling any engine off in config renormalizes scores without code changes.

## Milestone 9 — News intelligence engine

**Objectives:** wrap `news_analyzer` as the news pillar (rate-budgeted,
watchlist-first prioritization then liquidity-ranked coverage); news features
enter the PIT store (this starts the honest news history for ML); novelty and
decay features.
**Files modified:** none of the news internals; `intel/features/news.py` is an adapter.
**Tests:** adapter contract on canned articles; budget-respecting fetch plan; PIT append verified; degradation path (no Finnhub key → pillar skipped with visible record).
**Acceptance:** news pillar contributes to scores for covered symbols; uncovered symbols show "no coverage" not zero; existing News/Discover tabs unchanged.

## Milestone 10 — Fundamental & earnings engine

**Objectives:** statements via provider (24 h TTL), sector-relative winsorized
valuation/growth/quality z-scores; earnings calendar, surprise history, PEAD
window flag; slow-moving data cached aggressively.
**Tests:** golden fixtures from recorded statements; sector-relative math on synthetic sectors; staleness provenance.
**Acceptance:** fundamentals pillar live for ≥ 80% of the liquid universe (top 1500 by dollar volume) within provider budgets; N/A never fabricated (house rule).

## Milestone 11 — Insider & options engines

**Objectives:** insider transactions (Finnhub) → net-buy features with
cluster detection; options chains (yfinance) → IV rank, P/C OI ratio, skew.
Both strictly capability-gated; both explicitly labeled as derived from
chains/filings, not flow.
**Tests:** canned-chain fixtures incl. illiquid chains (wide/no quotes → NaN); insider aggregation windows; capability-gate skip records.
**Acceptance:** pillars enabled/disabled purely by config+capabilities; sweep time impact bounded via liquidity-ranked coverage caps.

## Milestone 12 — Macro & sector-rotation engine

**Objectives:** sector ETF RS + rotation ranks; universe-derived breadth (%
above 50/200 dma — computed from our own bar store, no new data cost); risk
regime (SPY trend state + realized-vol proxy); features broadcast to symbols
via sector membership.
**Tests:** regime state machine on synthetic regimes; breadth math golden test; broadcast join.
**Acceptance:** regime + rotation visible in reports; macro contribution appears in score explanations; FRED provider optional and off by default.

## Milestone 13 — ML feature pipeline

**Objectives:** PIT dataset builder; labels (fwd 21d excess return vs SPY,
quantile-binned) built from `t+1` opens; purged walk-forward splits with
embargo; leakage tests as first-class citizens; `reconstructed` flag rules
(bar-derived only) per ARCHITECTURE §13.
**Acceptance:** a documented notebook-free CLI (`python -m app.intel.scoring.ml.dataset …`) emits a train/val dataset with a data card (spans, coverage, label balance); leakage test suite passes (shuffled-label AUC ≈ 0.5; embargo violation detector fires on a constructed leak).

## Milestone 14 — Meta-model

**Objectives:** HistGradientBoosting default (+ LightGBM extra), isotonic
calibration, artifact versioning with metrics, shadow-mode scoring persisted
beside rule scores, SHAP/importances mapped into the Contribution tree,
config-gated blend (default `w_ml = 0`).
**Acceptance:** champion/challenger comparison report; blended mode changes scores only when explicitly enabled; every ML score explains itself in the same UI tree as rule scores.

## Milestone 15 — Backtesting integration

**Objectives:** score-threshold strategy in `app/backtest` reading PIT
score history (and reconstructed technical scores for pre-PIT dates, flagged);
cost model (spread + slippage bps by liquidity bucket); walk-forward harness
reuse from M13.
**Files modified:** `app/backtest/{config,signals,engine,runner}.py` (additive strategy type), Backtest tab gains the strategy option.
**Acceptance:** existing backtests reproduce exactly (regression fixtures); score strategy backtests run end-to-end with attribution; no-look-ahead truncation test extended to score inputs.

## Milestone 16 — Risk & portfolio engine

**Objectives:** ATR-scaled sizing, exposure/concentration limits, correlation
check, drawdown brake; paper portfolio store + rebalance proposals surfaced as
(edge-triggered) suggestions; integrates with existing Portfolio tab
read-only first.
**Acceptance:** proposals are explainable (each constraint names itself when binding); paper track record accrues in its own store; nothing writes to real holdings.

## Milestone 17 — Performance optimization

**Objectives:** profiling harness (`SweepReport` timings + cProfile scripts);
enforce/revise budgets; tune shard/process-pool split with measurements;
float32/categorical audits; only then micro-optimize hot spots.
**Acceptance:** documented before/after numbers; budgets in §12 of ARCHITECTURE met or renegotiated in an ADR; no correctness regressions (full suite green).

## Milestone 18 — Production hardening

**Objectives:** headless CLI (`python -m app.intel sweep|score|report`),
launchd-schedulable daily sweep with notification digest, crash-safe stores
(atomic writes audit), packaging (`pip install -e .` documented, versioned
releases), operator docs, final ADR sweep.
**Acceptance:** a scheduled morning sweep runs unattended and produces the daily report + alerts; fresh-machine setup documented and rehearsed; ARCHITECTURE.md updated to "AS BUILT".

---

## Standing review cadence

At the close of every milestone: review the diff against ARCHITECTURE.md,
record deviations in an ADR, run the full suite + perf markers, update the
memory/docs, commit, and only then propose the next milestone.
