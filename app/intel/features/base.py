"""Feature-layer contracts (ARCHITECTURE.md §7): FeatureSpec, FeatureFrame,
SweepContext, FeatureEngine.

An engine is a pure batch computation: (context, bars-by-symbol) -> one
FeatureFrame whose float32 columns are exactly its declared specs. No
network inside compute() — data arrives via the context/bars; fetching is
the orchestration layer's job. Per-symbol failures become FailureRecords
riding on the frame (D9), never raised across the layer boundary.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

import pandas as pd

from app.intel.core.errors import FailureRecord
from app.intel.core.types import Capability, Pillar

# One process pool shared by every engine (M17): macOS spawn-starts workers
# in ~hundreds of ms each, so a per-engine `with ProcessPoolExecutor(...)`
# paid worker spawn + teardown ONCE PER ENGINE PER SWEEP — profiling showed
# that lifecycle dwarfing the actual compute. The pool is created lazily,
# reused across engines and sweeps, and replaced if it breaks.
_POOL: ProcessPoolExecutor | None = None
_POOL_WORKERS: int = 0


def shared_pool(max_workers: int) -> ProcessPoolExecutor:
    global _POOL, _POOL_WORKERS
    if _POOL is None or _POOL_WORKERS != max_workers:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = ProcessPoolExecutor(max_workers=max_workers)
        _POOL_WORKERS = max_workers
    return _POOL


def _discard_pool() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
    _POOL = None


@dataclass(frozen=True)
class FeatureSpec:
    """One feature's identity card. `key` is the stable column/persistence
    name; `lookback_bars` drives warm-up fetch depth; `higher_is_better`
    seeds the scoring layer's direction (None = contextual/level)."""

    key: str
    pillar: Pillar
    description: str
    lookback_bars: int
    requires: Capability = Capability.DAILY_BARS
    higher_is_better: bool | None = None


@dataclass(frozen=True, eq=False)
class SweepContext:
    """Everything an engine may consume beyond the bars themselves. Grows
    (additively) as milestones land; engines must tolerate absent optionals."""

    as_of: pd.Timestamp
    benchmark_close: pd.Series | None = None
    #: symbol -> sector name, from cached company profiles. Symbols absent
    #: here (or mapped to None/"") are the explicit "unknown" bucket:
    #: sector-relative features stay NaN for them — never faked against a
    #: meaningless cohort.
    sector_by_symbol: Mapping[str, str] | None = None
    #: symbol -> list of analyzed news-signal dicts ({signal, importance,
    #: confidence, timestamp, ...}), pre-fetched by the orchestration side
    #: (engines never touch the network). A symbol PRESENT with an empty
    #: list was scanned and is quiet — that is data; a symbol ABSENT was
    #: never covered and must stay NaN, never zero.
    news_signals: Mapping[str, list] | None = None
    #: symbol -> cached company-profile dict (fundamentals pillar).
    #: Coverage = fresh successful profile; stale/failed = absent = NaN.
    fundamentals: Mapping[str, dict] | None = None
    #: symbol -> {"next_report", "surprises"} (earnings pillar), fetched
    #: orchestration-side behind a 24h TTL cache.
    earnings: Mapping[str, dict] | None = None
    #: symbol -> {"transactions": [...]} insider FILINGS (insider pillar).
    #: Present-with-empty-list = filings were checked and none exist (data);
    #: absent = never covered = NaN.
    insider: Mapping[str, dict] | None = None
    #: symbol -> one near-expiry chain snapshot {"expiry", "days_to_expiry",
    #: "calls", "puts"} (options pillar). Chains, never order flow.
    options: Mapping[str, dict] | None = None
    #: sector name -> sector-ETF close series (macro pillar). Sectors absent
    #: here get NaN rotation features — never ranked on invented strength.
    sector_etf_close: Mapping[str, pd.Series] | None = None


@dataclass(frozen=True, eq=False)
class FeatureFrame:
    """One engine's output for one sweep: df indexed by symbol, columns =
    the engine's spec keys (float32; NaN = not computable), plus failure
    provenance for symbols that errored (their rows are absent)."""

    df: pd.DataFrame
    as_of: pd.Timestamp
    engine_key: str
    failures: tuple[FailureRecord, ...] = field(default=())


class FeatureEngine:
    """Base engine. Subclasses set the class attributes and implement
    specs()/compute(); registration via @register_engine puts an instance
    in the engine registry keyed by `key`."""

    key: str = "base"
    pillar: Pillar = Pillar.TECHNICAL
    cpu_bound: bool = False

    def specs(self) -> tuple[FeatureSpec, ...]:
        raise NotImplementedError

    def requires(self) -> Capability:
        return Capability.DAILY_BARS

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        raise NotImplementedError

    # ---- shared helpers ---------------------------------------------------------

    def empty_frame(self, ctx: SweepContext,
                    failures: tuple[FailureRecord, ...] = ()) -> FeatureFrame:
        df = pd.DataFrame(columns=[s.key for s in self.specs()], dtype="float32")
        df.index.name = "symbol"
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key,
                            failures=failures)


class PerSymbolBarEngine(FeatureEngine):
    """Scaffold for the common engine shape: one pure row of floats per
    symbol from its bars (plus an optional picklable context payload).

    Provides the whole compute() pipeline — fingerprint memoization,
    process-pool fan-out above PARALLEL_THRESHOLD with serial fallback,
    failure records, float32 frame assembly. Subclasses supply:

      chunk_fn()     -> a MODULE-LEVEL picklable  (items, payload) ->
                        ({symbol: row_dict}, [(symbol, error_str)])
      ctx_payload()  -> the picklable slice of SweepContext the rows depend
                        on (None if none). It is part of the memo key, so a
                        changed payload (e.g. new benchmark bar) recomputes.
    """

    cpu_bound = True
    PARALLEL_THRESHOLD = 256
    CHUNK = 64

    def __init__(self, max_workers: int = 0, memo_size: int = 16384):
        self._max_workers = max_workers          # 0 = auto (cores - 2)
        self._memo: "OrderedDict[tuple, dict[str, float]]" = OrderedDict()
        self._memo_size = memo_size
        self.memo_hits = 0
        self.memo_misses = 0

    # ---- subclass hooks ---------------------------------------------------------

    def chunk_fn(self):
        raise NotImplementedError

    def ctx_payload(self, ctx: SweepContext):
        return None

    def post_process(self, df: pd.DataFrame, ctx: SweepContext) -> pd.DataFrame:
        """Cross-sectional pass over the assembled per-symbol rows, run on
        EVERY compute (never memoized — it may depend on context like the
        sector map that isn't part of the per-symbol memo key). Receives the
        raw frame BEFORE spec-reindexing, so chunk rows may carry private
        working columns (prefix "_") that this hook consumes and the reindex
        then drops."""
        return df

    # ---- pipeline -----------------------------------------------------------------

    def compute(self, ctx: SweepContext,
                bars: Mapping[str, pd.DataFrame]) -> FeatureFrame:
        from app.intel.data.cache import bars_fingerprint

        if not bars:
            return self.empty_frame(ctx)

        payload = self.ctx_payload(ctx)
        payload_fp = (bars_fingerprint(payload)
                      if isinstance(payload, (pd.Series, pd.DataFrame)) else payload)

        rows: dict[str, dict[str, float]] = {}
        todo: list[tuple[str, pd.DataFrame, tuple]] = []
        for symbol, frame in bars.items():
            memo_key = (bars_fingerprint(frame), payload_fp)
            cached = self._memo.get(memo_key)
            if cached is not None:
                self._memo.move_to_end(memo_key)
                self.memo_hits += 1
                rows[symbol] = cached
            else:
                self.memo_misses += 1
                todo.append((symbol, frame, memo_key))

        errors: list[tuple[str, str]] = []
        if todo:
            fresh, errors = self._compute_todo(todo, payload)
            keys_by_symbol = {symbol: memo_key for symbol, _f, memo_key in todo}
            for symbol, row in fresh.items():
                rows[symbol] = row
                self._memo[keys_by_symbol[symbol]] = row
                self._memo.move_to_end(keys_by_symbol[symbol])
            while len(self._memo) > self._memo_size:
                self._memo.popitem(last=False)

        columns = [s.key for s in self.specs()]
        df = pd.DataFrame.from_dict(rows, orient="index")
        df = df.reindex(index=[s for s in bars if s in rows])
        df = self.post_process(df, ctx)
        df = df.reindex(columns=columns)
        df = df.astype("float32")
        df.index.name = "symbol"

        as_of_str = str(ctx.as_of)
        failures = tuple(
            FailureRecord(symbol=symbol, engine=self.key, kind="compute_error",
                          detail=detail, as_of=as_of_str)
            for symbol, detail in errors)
        return FeatureFrame(df=df, as_of=ctx.as_of, engine_key=self.key,
                            failures=failures)

    def _compute_todo(self, todo, payload):
        fn = self.chunk_fn()
        items = [(symbol, frame) for symbol, frame, _k in todo]
        if len(items) < self.PARALLEL_THRESHOLD or self._workers() == 1:
            return fn(items, payload)
        chunks = [items[i:i + self.CHUNK] for i in range(0, len(items), self.CHUNK)]
        rows: dict[str, dict[str, float]] = {}
        errors: list[tuple[str, str]] = []
        try:
            pool = shared_pool(self._workers())
            for chunk_rows, chunk_errors in pool.map(
                    fn, chunks, [payload] * len(chunks)):
                rows.update(chunk_rows)
                errors.extend(chunk_errors)
        except BrokenProcessPool:
            _discard_pool()               # poisoned pool: replace, run serial
            return fn(items, payload)
        except Exception:  # noqa: BLE001 — pool failure (sandbox, spawn) -> serial fallback
            return fn(items, payload)
        return rows, errors

    def _workers(self) -> int:
        if self._max_workers > 0:
            return self._max_workers
        return max(1, (os.cpu_count() or 4) - 2)

    @property
    def cache_info(self) -> dict:
        return {"hits": self.memo_hits, "misses": self.memo_misses,
                "size": len(self._memo)}
