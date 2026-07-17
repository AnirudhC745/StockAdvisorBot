# Stonks Market Intelligence Platform — Architecture

**Status:** AS BUILT — all 18 milestones delivered (2026-07-16), ADRs 0001–0018
**Author:** Lead Architect session, 2026-07-15
**Companion doc:** [ROADMAP.md](ROADMAP.md)

**As-built deviations from the proposal** (each recorded in its ADR):

- `orchestration/dag.py` and `parallel.py` were never created — no engine
  ever declared a dependency, so registry order remains the topological
  order (ADR 0008). The seam stays open.
- FRED / MACRO_SERIES provider unbuilt by choice; the capability exists,
  nothing advertises it, and the ProviderSet routing test uses it as the
  unrouted probe (ADR 0012).
- Options iv_rank deferred until the PIT store accrues its own IV history
  (ADR 0011). The options pillar is fully contextual (weight reserved).
- Engine process pools were consolidated into ONE shared executor and the
  5k perf budget re-tightened 75s → 50s (measured 34.6s, ADR 0017).
- Sector/exchange categorical dtypes were never needed — the feature
  frame is purely numeric float32 (ADR 0017 audit).

---

## 1. Purpose

Evolve the existing Stonks desktop app into a modular market-intelligence
platform that analyzes 1,000–5,000 US equities daily across multiple pillars —
technical, market structure, volume, news, fundamentals, earnings, insider
activity, options, sector rotation, macro — and produces **scored, explained,
point-in-time-honest** signals suitable for systematic research.

This document is the implementation contract: another senior engineer should
be able to build any milestone from it without guessing.

---

## 2. Ground truth — what exists today

The platform is **not** greenfield. The app already contains working versions
of several planned subsystems. The architecture's first job is to put clean
interfaces around them, not rewrite them.

| Existing asset | Location | Verdict |
|---|---|---|
| Universe service (~5.6k NYSE/NASDAQ/AMEX, TTL-cached) | `app/screener/universe.py` | Keep; wrap |
| Provider abstraction w/ registry (`get_provider`, `register`) | `app/screener/providers.py` | Extend into capability model |
| Sharded bar cache (32 hash shards, freshness windows, delta top-ups) | `app/screener/store.py`, `scanner.py` | Keep semantics; migrate format |
| Indicator/metrics engine (~40 vetted metrics incl. RS vs SPY, golden cross) | `app/screener/indicators.py` | Extract as Technical engine |
| Streaming universe sweep (flat memory, shard-at-a-time) | `app/screener/scanner.py` (`scan`, `stream_universe_bars`) | The orchestration seed |
| Causal, vectorized backtester with truncation-tested no-look-ahead | `app/backtest/` | Keep; integrate with scoring |
| Signal attribution (`firing_reasons`) | `app/backtest/signals.py` | Seed of the explainability pipeline |
| News engine (Finnhub + rule-based/LLM hybrid, relevance filter, graceful degradation) | `app/news_*.py` | Wrap as News pillar engine |
| Alert poller (edge-triggered state transitions, market-hours gate) | `app/poller.py`, `app/strategies.py` | Becomes a scoring consumer |
| Indicator registry pattern (one spec, built-in + user-defined, UI-agnostic compute) | `app/charts/registry.py` | The template for the engine registry |
| Additive state-schema evolution | `app/storage.py` (`DEFAULT_STATE` backfill) | Keep convention |

**Known technical debt (verified in-code):**

1. **No `tests/` directory.** Verification lives in session-scratchpad smoke
   scripts. One of them once wrote test state into the real `state.json`.
   Fixing this is Milestone 1, not an afterthought.
2. **Two parallel yfinance fetch paths** — `app/data.py`/`app/chart_data.py`
   vs `app/screener/providers.py` — with different tz handling and no shared
   rate limiting.
3. **Poller is N+1:** `fetch_quote()` calls `ticker.get_info()` per symbol per
   poll cycle — fine for a watchlist, unusable at universe scale (the
   market-wide crossover sweep already had to bypass it).
4. **`state.json` is a grab bag:** portfolio, settings, alert history, news
   history, chart layouts all in one JSON file with unbounded lists.
5. **Six+ `QThread` subclasses** each hand-rolling lifecycle
   (cancel/wait/generation counters). It works, but every new feature re-derives
   the same pattern.
6. **Single git commit; no `pyproject.toml`;** dependency list only in
   `requirements.txt`.

---

## 3. Constraints & non-goals

An honest architecture states its entitlements. We build on **free data
sources** on a **single machine**. That bounds what "institutional-grade"
means here, and pretending otherwise would corrupt the design.

| Constraint | Consequence in the design |
|---|---|
| yfinance: delayed/near-real-time quotes, daily+intraday bars, statements, options *chains* (not flow), holders | No true options-flow engine; options pillar = IV rank / OI skew / put-call from chains. Quotes treated as "as of fetch", never tick-accurate. |
| Finnhub free tier: company news, basic insider data, 60 calls/min | News/insider engines are rate-budgeted and capability-gated. |
| No historical point-in-time vendor archive | We **accrue our own PIT history** from the day the feature store ships (D4). Backtests before that date use bar-derived features only, and say so. Survivorship bias in the current universe list is documented, not hidden. |
| Single machine, desktop app | Parallelism = process pool over shards; distribution is a seam, not a dependency. |
| Solo-maintained codebase | Prefer boring, debuggable technology. Every abstraction must pay rent. |

**Non-goals:** order execution/brokerage, HFT/latency-sensitive strategies,
level-2 data, multi-user server deployment (the design leaves a seam for a
headless CLI + scheduled runs, which is as far as we go).

---

## 4. Architectural principles (decisions + trade-offs)

Each decision records the *why* and the rejected alternative, ADR-style.

**D1 — Strangler fig, not rewrite.** New code lives in a UI-independent
package `app/intel/`. Existing tabs keep working every single milestone;
existing engines get *extracted behind interfaces* with equivalence tests, not
reimplemented. *Rejected:* big-bang rewrite (destroys a working app and all
its accumulated fixes — e.g. the tz-handling, Yahoo crumb retry, and
NaN-never-fabricate lessons already encoded in the screener).

**D2 — Strict one-way layering.**
`core ← data ← features ← scoring ← decision`, with `orchestration`
coordinating and `app/ui` strictly a consumer. `app.intel` never imports
PySide6 — enforced by a test that imports the whole platform headless and
asserts no Qt module loaded. *Why:* the single most common failure mode in
this codebase's history is logic trapped inside tabs; the layer test makes
regression impossible rather than merely discouraged.

**D3 — Capability-based provider abstraction.** One `MarketDataProvider`
protocol with explicit `Capability` flags; engines declare requirements and
are auto-skipped (with a visible skip record) when entitlements are missing.
The platform-wide data contract is inherited from the screener: **missing data
is NaN plus provenance — never fabricated.** *Rejected:* per-source ad-hoc
clients (that's the current duplication we're eliminating).

**D4 — Append-only point-in-time feature store.** Every sweep appends feature
snapshots partitioned by `as_of` date; history is never overwritten. ML
training and backtests read via as-of joins. *Why:* PIT correctness is the
one property you cannot retrofit — if today's values overwrite yesterday's,
honest ML labels become unrecoverable. It also progressively cures
survivorship bias for data collected from now on. *Trade-off:* disk usage
(~5k symbols × ~100 features × 250 days ≈ manageable Parquet; a retention
policy caps it).

**D5 — One engine registry for all pillars.** `FeatureEngine` protocol +
registry, mirroring `app/charts/registry.py`, which already proved (with the
custom-indicator builder) that "built-in and user-defined are
indistinguishable downstream" works in this codebase. Config decides which
engines run and their scoring weights.

**D6 — Rules first, ML second, explainability always.** The composite scorer
is a weighted sum producing an additive **contribution tree** per symbol. The
ML meta-model (Milestones 13–14) is an optional, config-gated *blend* — never
a replacement of the explainable path. *Why:* cold start (no PIT history yet
to train on), trust (a score you can't decompose is a score you can't debug),
and the backtester's `firing_reasons` shows attribution is already the house
style.

**D7 — Three-tier caching, one invalidation rule.**
(a) in-process memoization keyed by `(symbol, last_bar_ts, n_bars, params_hash)`;
(b) the Parquet feature/bar stores; (c) raw provider TTL cache (bars ~15 min
market hours, fundamentals ~24 h, news ~5 min). The fingerprint in (a) is the
*only* coherence mechanism — if bars changed, the fingerprint changed.
*Rejected:* time-based invalidation of computed features (races with delayed
bar arrivals).

**D8 — Shard-parallel compute.** Keep the 32-shard hash partition as the unit
of both storage and parallelism. CPU-bound engines run under a
`ProcessPoolExecutor` over shards; IO stays on threads. Compute functions are
pure `(bars, params) → frame` so they're memoizable, testable, and — later —
shippable to a distributed executor without redesign. *Rejected for now:*
Dask/Ray (real dependency weight for a single-machine app; the shard boundary
is deliberately the future seam).

**D9 — Failures are data.** Typed hierarchy (`DataUnavailable`,
`RateLimited(retry_after)`, `StaleData`, `ComputeError`, `ConfigError`). A
sweep never aborts on one bad symbol: failures become NaN + a `FailureRecord`
in the sweep report. Per-provider circuit breaker with exponential backoff.
This formalizes what `scanner.py` already does informally.

**D10 — Frozen config, injected explicitly.** An `IntelConfig` frozen
dataclass tree: defaults in code → optional TOML overlay in app-support →
per-run overrides. Composition root at startup; no module-level mutable
singletons (import-time registries are populate-once). *Why:* the two
startup-ordering persistence bugs already hit in the Screener both came from
implicit load-order state.

**D11 — Observability as data.** Structured logging (stdlib + JSON formatter,
`run_id` bound per sweep) *plus* a `SweepReport` object: per-engine timings,
symbols processed/skipped/failed, cache hit rates. Reports persist beside the
feature store so performance regressions are diffable, not anecdotal.

**D12 — Test taxonomy is part of the architecture.**
- **Equivalence tests** during every extraction (new engine output ==
  legacy `screener/indicators.py` output on golden fixtures) — this is what
  makes the strangler fig safe;
- a reusable **`assert_no_lookahead`** truncation-invariance harness (the
  backtester's proven trick, promoted to a platform-wide gate applied to every
  engine);
- provider **contract tests** on recorded fixtures (no network in CI);
- **perf budget** tests behind a `pytest -m perf` marker;
- property/fuzz tests for the config loader and PIT as-of joins.

**D13 — Composition over inheritance; protocols over base classes.**
`typing.Protocol` for all seams (provider, engine, store, scorer, notifier).
Frozen dataclasses for all value types. Enums for closed vocabularies
(Pillar, Timeframe, Capability, Verdict). No global mutable state.

---

## 5. System overview

```
                         ┌────────────────────────────────────────────────┐
   DELIVERY              │  PySide6 tabs · macOS alerts · reports · CLI   │
                         └───────────────▲────────────────────────────────┘
                                         │ read-only facades (frames, score cards, reports)
                         ┌───────────────┴────────────────────────────────┐
   ORCHESTRATION         │  UniverseSweep: plan → fetch → compute → score │
                         │  → persist → report      (DAG over engines)    │
                         └───▲─────────────▲──────────────▲───────────────┘
                             │             │              │
                  ┌──────────┴───┐  ┌──────┴───────┐  ┌───┴──────────────┐
   DECISION       │ signals/risk │  │   SCORING    │  │   explainability │
                  │ portfolio    │  │ composite +  │  │ contribution tree│
                  └──────▲───────┘  │ ML meta-model│  └───▲──────────────┘
                         │          └──────▲───────┘      │
                         │                 │              │
                  ┌──────┴─────────────────┴──────────────┴───┐
   FEATURES       │  FeatureEngine registry — one per pillar: │
                  │  technical · structure · trend/RS · volume│
                  │  patterns · news · fundamentals · earnings│
                  │  insider · options · macro/sector         │
                  └──────▲────────────────────────────────────┘
                         │ FeatureFrame (symbols × features, as_of-stamped)
                  ┌──────┴────────────────────────────────────┐
   DATA           │ providers (capability-gated) · BarStore    │
                  │ raw TTL cache · PIT feature store · universe│
                  └──────▲────────────────────────────────────┘
                         │
                  ┌──────┴────────────────────────────────────┐
   CORE           │ config · types · errors · logging ·        │
                  │ registry · clock                            │
                  └────────────────────────────────────────────┘
```

**Dependency rule:** an arrow may only point downward. `intel` never imports
`app.ui`. The UI imports `intel` facades only.

### Data flow of one daily sweep

```
UniverseService ──symbols──▶ SweepPlanner ──shards──▶ per shard:
  BarStore.ensure_fresh(shard)          (IO threads, provider-budgeted)
  for each enabled engine (topo order): (process pool for cpu_bound engines)
      FeatureEngine.compute(bars, ctx) ─▶ FeatureFrame
  FeatureStore.append(frames, as_of)    (PIT, Parquet)
CompositeScorer.score(joined frame) ───▶ ScoreCards + contribution trees
SignalPolicy.evaluate(score history) ──▶ TradeIdeas (edge-triggered)
SweepReport persisted; UI/alert facades read the results
```

### Class relationships (core contracts)

```mermaid
classDiagram
    class MarketDataProvider {<<Protocol>> +name +capabilities() +fetch_bars() +fetch_profiles() +fetch_news() +fetch_fundamentals() +fetch_options_chain()}
    class BarStore {+ensure_fresh(shard, policy) +bars(symbol) +fingerprint(symbol)}
    class FeatureSpec {+key +pillar +requires +lookback_bars +description}
    class FeatureEngine {<<Protocol>> +key +pillar +cpu_bound +specs() +requires() +compute(ctx, bars) FeatureFrame}
    class FeatureFrame {+df +as_of +engine_key +failures}
    class FeatureStore {+append(frame) +as_of(date) +history(keys, window)}
    class CompositeScorer {+score(frame, weights) ScoreCard[]}
    class ScoreCard {+symbol +as_of +total +pillars: Contribution[]}
    class Contribution {+name +weight +raw +normalized +points +children}
    class SignalPolicy {+evaluate(cards, prior_state) TradeIdea[]}
    class UniverseSweep {+run(config) SweepReport}
    MarketDataProvider <.. BarStore
    BarStore <.. UniverseSweep
    FeatureEngine <.. UniverseSweep
    FeatureEngine --> FeatureFrame
    FeatureFrame --> FeatureStore
    FeatureStore <.. CompositeScorer
    CompositeScorer --> ScoreCard
    ScoreCard --> Contribution
    ScoreCard <.. SignalPolicy
```

---

## 6. Package layout

```
app/
  intel/                          # NEW — the platform. Never imports PySide6.
    __init__.py                   # public facade re-exports only
    core/
      config.py                   # IntelConfig tree, load_config(), TOML overlay
      types.py                    # Symbol, Pillar, Timeframe, Capability, AsOf …
      errors.py                   # IntelError hierarchy, FailureRecord
      logging.py                  # get_logger, bind_run(run_id), log_timed()
      registry.py                 # Registry[T]; @register decorators
      clock.py                    # Clock protocol (SystemClock / FrozenClock)
    data/
      providers/
        base.py                   # MarketDataProvider protocol, Capability flags
        yfinance_provider.py      # unifies app/data.py + screener/providers.py paths
        finnhub_provider.py       # news + insider (wraps app/news_data.py)
        fred_provider.py          # macro (optional; capability-gated)
        budget.py                 # RateBudget, CircuitBreaker
      bars.py                     # BarStore (sharded Parquet), FreshnessPolicy
      cache.py                    # TTL raw cache; fingerprint(); memoize()
      pit.py                      # PointInTimeStore: append/as_of/history/retention
      universe.py                 # UniverseService (wraps screener/universe.py)
    features/
      base.py                     # FeatureSpec, FeatureFrame, FeatureEngine protocol
      registry.py                 # engine + feature-spec registries
      technical.py                # M3  (extraction of screener/indicators.py)
      structure.py                # M4  swings, S/R, ranges, gaps, regime
      trend_rs.py                 # M5  multi-TF trend, relative strength
      volume.py                   # M6  A/D, OBV slope, unusual volume, liquidity
      patterns.py                 # M7  candlestick + chart patterns
      news.py                     # M9  adapter over app/news_analyzer
      fundamentals.py             # M10 statements, valuation z-scores
      earnings.py                 # M10 calendar, surprises, drift window
      insider.py                  # M11 Finnhub insider transactions
      options.py                  # M11 IV rank, P/C ratio, OI skew (chains)
      macro.py                    # M12 sector rotation, breadth, risk regime
    scoring/
      composite.py                # weighted pillar scorer
      normalize.py                # cross-sectional z-score / percentile / winsorize
      explain.py                  # Contribution tree, text & dict renderers
      ml/
        dataset.py                # M13 PIT dataset builder (as-of joins)
        labels.py                 # forward excess-return labels, embargo
        model.py                  # M14 meta-model wrapper (optional dep)
        validate.py               # purged walk-forward CV
    decision/
      signals.py                  # SignalPolicy: score → edge-triggered TradeIdea
      risk.py                     # M16 position sizing, exposure limits
      portfolio.py                # M16 paper portfolio, rebalance proposals
    orchestration/
      sweep.py                    # UniverseSweep, SweepReport
      dag.py                      # engine dependency resolution
      parallel.py                 # shard chunking, ProcessPool/Thread executors
    reports/
      daily.py                    # daily intelligence snapshot artifact
  # ── existing modules: unchanged, progressively delegating into intel ──
  screener/ …  backtest/ …  charts/ …  ui/ …  data.py  storage.py  poller.py …
tests/
  intel/                          # mirrors app/intel exactly
    conftest.py                   # fixtures: synthetic bars, FakeProvider, tmp stores
    harness/lookahead.py          # assert_no_lookahead(engine, bars)
    golden/                       # CSV fixtures for equivalence tests
  legacy/                         # the migrated scratchpad smoke tests
docs/architecture/                # this doc, ROADMAP.md, adr/NNN-*.md
pyproject.toml                    # NEW — package metadata, pytest config, extras
```

Storage on disk (app-support dir, beside the existing `screener/` cache):

```
~/Library/Application Support/StockAdvisorBot/
  intel/
    bars/shard-{00..31}.parquet        # migrated bar cache
    features/as_of=YYYY-MM-DD/*.parquet  # PIT store (partitioned)
    scores/as_of=YYYY-MM-DD/*.parquet
    raw-cache/…                        # TTL provider responses
    runs/YYYY-MM-DD/sweep-report.json
    models/{model_id}/artifact.bin + metrics.json
```

---

## 7. Core contracts (signatures)

These are binding interfaces; implementations may evolve, signatures may not
without an ADR.

```python
# intel/core/types.py
class Pillar(StrEnum):
    TECHNICAL = "technical"; STRUCTURE = "structure"; TREND_RS = "trend_rs"
    VOLUME = "volume"; PATTERNS = "patterns"; NEWS = "news"
    FUNDAMENTALS = "fundamentals"; EARNINGS = "earnings"
    INSIDER = "insider"; OPTIONS = "options"; MACRO = "macro"

class Capability(Flag):
    DAILY_BARS = auto(); INTRADAY_BARS = auto(); PROFILES = auto()
    FUNDAMENTALS = auto(); NEWS = auto(); EARNINGS = auto()
    INSIDER = auto(); OPTIONS_CHAIN = auto(); MACRO_SERIES = auto()

# intel/data/providers/base.py
class MarketDataProvider(Protocol):
    name: str
    def capabilities(self) -> Capability: ...
    def fetch_bars(self, symbols: Sequence[str], timeframe: Timeframe,
                   period: str) -> dict[str, pd.DataFrame]: ...
    def fetch_profiles(self, symbols: Sequence[str]) -> dict[str, dict]: ...
    def fetch_news(self, symbol: str, since: date) -> list[Article]: ...
    def fetch_fundamentals(self, symbol: str) -> Fundamentals | None: ...
    def fetch_options_chain(self, symbol: str) -> OptionsChain | None: ...
    # Any method whose Capability flag is absent raises DataUnavailable.

# intel/features/base.py
@dataclass(frozen=True)
class FeatureSpec:
    key: str                      # "rsi14", "rs_63d_vs_spy", "iv_rank_252d"
    pillar: Pillar
    description: str
    requires: Capability
    lookback_bars: int            # drives warm-up fetch depth
    higher_is_better: bool | None # None = non-directional / contextual

@dataclass(frozen=True)
class FeatureFrame:
    df: pd.DataFrame              # index=symbol, columns=feature keys, float32
    as_of: pd.Timestamp
    engine_key: str
    failures: tuple[FailureRecord, ...] = ()

class FeatureEngine(Protocol):
    key: str
    pillar: Pillar
    cpu_bound: bool               # routes to process pool vs inline
    def specs(self) -> tuple[FeatureSpec, ...]: ...
    def requires(self) -> Capability: ...
    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame: ...

# intel/scoring/explain.py
@dataclass(frozen=True)
class Contribution:
    name: str; weight: float; raw: float | None
    normalized: float | None      # cross-sectional z/percentile
    points: float                 # weight × normalized (additive)
    children: tuple["Contribution", ...] = ()

@dataclass(frozen=True)
class ScoreCard:
    symbol: str; as_of: pd.Timestamp
    total: float                  # 0–100
    pillars: tuple[Contribution, ...]
    def explain(self, depth: int = 2) -> str: ...   # human rendering

# intel/orchestration/sweep.py
@dataclass(frozen=True)
class SweepReport:
    run_id: str; as_of: pd.Timestamp
    symbols_total: int; symbols_ok: int
    engine_timings: Mapping[str, float]
    skipped_engines: tuple[tuple[str, str], ...]   # (engine, reason)
    failures: tuple[FailureRecord, ...]
    cache: Mapping[str, float]                     # hit rates per tier

class UniverseSweep:
    def __init__(self, config: IntelConfig, providers: ProviderSet,
                 bar_store: BarStore, feature_store: PointInTimeStore,
                 engines: Sequence[FeatureEngine], clock: Clock): ...
    def run(self, symbols: Sequence[str] | None = None,
            progress: ProgressFn | None = None,
            cancel: CancelFn | None = None) -> SweepReport: ...
```

**Config system** (`intel/core/config.py`): nested frozen dataclasses —
`IntelConfig(data=DataConfig, engines=EnginesConfig, scoring=ScoringConfig,
decision=DecisionConfig, runtime=RuntimeConfig)`. `load_config()` merges:
dataclass defaults → `intel.toml` in app-support (created with commented
defaults on first run) → explicit overrides dict. Validation at load raises
`ConfigError` listing *all* violations, not the first. The UI Settings tab
becomes an editor for a subset of this file; `state.json["settings"]` remains
for legacy app settings and is bridged, not duplicated.

**Error handling** (`intel/core/errors.py`): `IntelError` → `DataError`
(`DataUnavailable`, `RateLimited(retry_after: float)`, `StaleData`) |
`ComputeError` | `ConfigError` | `StoreError`. `FailureRecord(symbol, engine,
kind, detail, as_of)` is a frozen dataclass — failures travel in reports and
frames, exceptions stay within their layer.

**Logging** (`intel/core/logging.py`): stdlib `logging` with a JSON formatter
option; `bind_run(run_id)` context manager injects `run_id`/`engine` via a
`ContextVar` filter; `log_timed(logger, "engine:technical")` context manager
records wall time into the active `SweepReport`. No third-party logging deps.

---

## 8. Data layer specifics

**BarStore.** Preserves the screener's proven semantics — 32 hash shards,
freshness window, gap-only top-ups, tail truncation — behind a protocol. The
storage format migrates pickle → Parquet (schema evolution, mmap-able, 3–5×
smaller, no arbitrary-code-execution risk on load). Migration is lazy: read
pickle if Parquet absent, write Parquet always, delete pickles after one
successful full sweep. `fingerprint(symbol) -> (last_bar_ts, n_bars, digest)`
is the memoization key input (D7).

**Raw TTL cache.** Provider adapters cache raw responses keyed by
`(provider, endpoint, symbol, params)` with per-data-class TTLs. This
insulates the platform from double-fetching when two engines need the same
upstream call in one sweep.

**Point-in-time store.** `append(frame)` writes
`features/as_of=DATE/{engine_key}.parquet` (append-only; re-running a sweep
the same day overwrites only that day's partition — idempotent by day,
immutable across days). `as_of(date)` returns the last snapshot ≤ date
(as-of join). `history(keys, window)` returns a long frame for ML/backtests.
`retention(days)` prunes old partitions (default: keep everything; features
are small). Scores persist the same way — the platform's own predictions
become auditable data.

**Rate budgeting.** `RateBudget(calls_per_min)` token bucket per provider;
`CircuitBreaker(failures=5, cooldown=300s)` per provider. Both are injected
into adapters, and their state appears in `SweepReport.cache`/failures — rate
problems must be visible, not mysterious slowdowns.

---

## 9. Feature engines — catalog

Every engine: pure compute over supplied bars/data, NaN for insufficient
history, declared lookback, no network inside `compute()` (data arrives via
ctx/bars — fetching is orchestration's job). Initial feature sets:

| Engine | Representative features (initial set) |
|---|---|
| technical | the existing ~40 snapshot metrics: sma/ema ladders + slopes, rsi14, macd histo, atr_pct, bollinger %B, adx, stoch, obv slope, 52w position, golden/death cross recency |
| structure | swing highs/lows (fractal), distance to support/resistance, base length, range compression (NR7/inside days), gap stats, 20d high/low breakout flags |
| trend_rs | multi-horizon returns (1/5/21/63/126/252d), RS vs SPY and vs sector ETF (21/63d), trend quality (R² of log-price fit), MA alignment score |
| volume | relative volume (1/5/20d), dollar volume, up/down volume ratio, accumulation-distribution slope, volume-at-breakout confirmation |
| patterns | engulfing/hammer/doji/star familes (vectorized OHLC predicates), consolidation-breakout, 52w-high proximity pattern, each with a 0–1 confidence |
| news | 7d signal counts by direction, importance-weighted net sentiment, novelty (first-mention flag), source-credibility-weighted score — from the existing engine |
| fundamentals | valuation vs sector (PE/PS/EV-EBITDA z-scores), margin trends, revenue/EPS growth, debt ratios — sector-relative, winsorized |
| earnings | days to next report, last surprise %, surprise streak, post-earnings drift window flag, estimate revision direction |
| insider | net insider buys (30/90d, $-weighted), cluster-buy flag, officer-vs-director weighting |
| options | IV rank (252d), put/call OI ratio, near-the-money OI skew, term-structure slope — from chains; explicitly labeled "chains, not flow" |
| macro | sector-ETF relative strength & rotation rank, market breadth (% above 50/200dma from our own universe — free!), risk regime (SPY trend + VIX proxy) |

Cross-sectional normalization (z-score / percentile within the day's
universe, winsorized at configurable quantiles) lives in `scoring/normalize.py`
and is applied at scoring time, *not* baked into stored features — raw values
stay raw in the PIT store so normalization changes never corrupt history.

---

## 10. Scoring & explainability

`CompositeScorer` consumes the day's joined feature frame + `ScoringConfig`
(pillar weights, per-feature weights & directions from `FeatureSpec`,
missing-pillar renormalization policy). Output per symbol: `ScoreCard` with a
contribution tree — total → pillar → feature — where each node's `points` sum
exactly to the parent. Renderers: one-line summary, expandable text tree, and
a dict for UI tables. Score cards persist to the PIT score store.

A skipped pillar (missing capability) renormalizes remaining weights and
stamps the card, so a symbol scored without fundamentals is never silently
comparable to one scored with them.

---

## 11. Decision layer

`SignalPolicy` turns score histories into **edge-triggered** trade ideas —
the poller's proven transition semantics generalized: enter-idea when score
crosses its threshold with hysteresis (e.g. trigger 80, release 70) and
minimum-persistence (N consecutive sweeps), exit-idea symmetric. Output
`TradeIdea(symbol, side, conviction, score_card, as_of)` feeds the existing
alert pipeline (macOS notifications + alert history) via an adapter.

`risk.py`/`portfolio.py` (M16): ATR-based position sizing, max
sector/position exposure, correlation-aware concentration checks, drawdown
brake; paper portfolio tracked in its own store (not `state.json`).

---

## 12. Orchestration & parallelism

`UniverseSweep.run()` pipeline per shard: ensure bars fresh (IO threads under
provider budgets) → run enabled engines in DAG order (engines may declare
`consumes: [engine_key]` for derived features) → append to PIT store. Engines
flagged `cpu_bound` execute in a `ProcessPoolExecutor(max_workers=cores-2)`
receiving `(shard_bars, params)` and returning plain DataFrames (picklable,
no Qt, no open handles). IO-bound engines (news, fundamentals) run on the
thread pool under their provider's `RateBudget`.

Progress/cancel callbacks preserved from `scanner.scan()` so the UI
integration keeps its current honest progress bars and cancellation.

**Performance budgets** (enforced by `pytest -m perf` on synthetic data, and
tracked per-run in SweepReports):

| Stage | Budget (5k symbols, daily bars, warm cache) |
|---|---|
| full sweep, all engines + scoring (perf gate) | ≤ 50 s — AS BUILT ADR 0017 (measured 34.6 s) |
| scoring + explanation | ≤ 5 s (measured ≈1.2 s after vectorization) |
| full sweep incl. warm-cache IO | ≤ 3 min |
| cold-cache full sweep | bounded by provider budgets; streamed, flat memory |

Memory: float32 feature frames; shard-streamed bars (never all in RAM —
existing pattern). (Categorical dtypes proved unnecessary — the wide
frame is purely numeric; ADR 0017.)

---

## 13. ML integration plan

Phase A (M13): `dataset.py` builds training matrices strictly from the PIT
store: features as-of `t`, label = forward 21d return vs SPY from `t+1` open
(quantile-binned), joined per symbol-date. Purged walk-forward splits with
embargo ≥ label horizon. Until the PIT store has accrued enough history,
bar-derivable features can be *reconstructed* point-in-time (they're causal
functions of bars) — clearly flagged `reconstructed=True`; news/fundamental
features are **never** reconstructed (no honest history exists).

Phase B (M14): meta-model = sklearn `HistGradientBoostingClassifier` default
(zero new hard deps), LightGBM as optional extra. Isotonic calibration on
validation folds. Explainability: SHAP if installed, else permutation/gain
importances — mapped into the same `Contribution` tree so the UI renders ML
and rule scores identically. Model artifacts versioned in
`intel/models/{id}/` with `metrics.json` (CV scores, calibration curve,
feature importances, train-data span). Champion/challenger: new models score
in shadow (persisted, not user-facing) until promoted in config.

The blended score is `w_rules × composite + w_ml × calibrated_ml` with
`w_ml = 0` by default.

---

## 14. Plugin architecture

The registry is the plugin system (proven by the charts custom-indicator
pipeline):

1. **Built-ins** register via `@register_engine` at import of
   `intel.features.builtin`.
2. **User indicator pipelines** from the chart builder
   (`chart_custom_indicators` in state) compile to `FeatureEngine`s via the
   existing `custom_eval` evaluator — user-defined features can participate in
   scoring with config-assigned weights.
3. **Future third-party plugins:** a `plugins/` dir scanned for entry-point
   modules exposing `get_engines() -> list[FeatureEngine]`; sandboxed by the
   same contract (pure compute, declared capabilities). Deferred until needed;
   the seam costs nothing now.

Engines, providers, scorers, and signal policies are all registry-resolved by
key from config — every subsystem is replaceable without touching its
consumers (D2 + D13).

---

## 15. Migration strategy (backward compatibility)

Strangler-fig sequence, one consumer at a time, each with equivalence tests:

1. **Bars:** screener `store.py` reads/writes via `intel.data.bars` (format
   migration under the hood); `scanner.scan()` signature unchanged.
2. **Technical features:** `screener/indicators.snapshot()` becomes a thin
   call into the technical engine; snapshot column names preserved;
   golden-file equivalence gate.
3. **Screener snapshot:** becomes a materialized view over the feature store
   (identity + profile columns joined to feature columns); `SnapshotModel`,
   filters, and presets untouched.
4. **Alerts:** `strategies.py` readings re-expressed as `SignalPolicy`
   consumers; `last_strategy_state` edge-triggering preserved; the
   market-wide crossover sweep becomes a thin SignalPolicy over the trend
   engine.
5. **News:** `news_analyzer.analyze()` wrapped as the news engine; Tab and
   Discover flows unchanged.
6. **Backtester:** gains a score-driven strategy (enter on score threshold)
   next to its existing per-strategy signals, reading the same PIT store.

Invariants for every milestone: `./run.sh` launches, every tab works, the
full test suite passes, `state.json` only ever gains keys (existing
`DEFAULT_STATE` backfill convention).

---

## 16. Risks

| Risk | Mitigation |
|---|---|
| yfinance API instability (it scrapes Yahoo) | Single adapter chokepoint; contract tests on recorded fixtures catch drift; circuit breaker prevents cascade; provider swap is one registry entry |
| Rate limits under universe-scale news/fundamentals | Capability budgets + prioritized fetch (watchlist first, then by liquidity); engines degrade to stale-with-provenance |
| PIT store grows unbounded | Partition retention policy + Parquet compression; scores/features ~MBs/day at 5k×150 float32 |
| Process-pool serialization overhead eats the parallel win | Perf harness in M1 measures before committing; engines can be forced inline via config; shard-level batching amortizes pickling |
| Solo maintainer bus-factor | Everything in this doc + ADRs; tests as executable spec; boring stdlib-first tech choices |
| Scope creep (this prompt lists 12+ pillars) | Roadmap gates: no milestone starts until the previous one's acceptance criteria pass |
