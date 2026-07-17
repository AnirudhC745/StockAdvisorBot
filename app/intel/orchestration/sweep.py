"""UniverseSweep — one dated pass: bars -> every enabled engine -> one wide
feature frame -> composite score cards -> the point-in-time store.

Design commitments (ARCHITECTURE.md §12, D9, D11):
  * A sweep never aborts. A failing engine is skipped WITH a visible
    reason; failing symbols ride along as FailureRecords.
  * Observability is data: per-engine wall time, memo hit rates, and
    coverage land in the SweepReport, which persists beside the results.
  * Persistence is idempotent by day: re-running today overwrites today's
    partitions and nothing else (PointInTimeStore semantics).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import pandas as pd

from app.intel.core.clock import Clock, SystemClock
from app.intel.core.config import IntelConfig
from app.intel.core.errors import FailureRecord
from app.intel.core.logging import get_logger
from app.intel.data.pit import PointInTimeStore
from app.intel.features import builtin as _builtin  # noqa: F401 — populates the registry
from app.intel.features import registry as feature_registry
from app.intel.features.base import FeatureEngine, SweepContext
from app.intel.scoring.composite import CompositeScorer
from app.intel.scoring.explain import ScoreCard

log = get_logger("orchestration.sweep")

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


@dataclass(frozen=True)
class SweepReport:
    run_id: str
    as_of: str
    symbols_total: int
    symbols_ok: int
    duration_s: float
    engine_timings: Mapping[str, float]
    engine_memo: Mapping[str, dict]
    skipped_engines: tuple[tuple[str, str], ...] = field(default=())
    failures: tuple[FailureRecord, ...] = field(default=())
    #: set when a meta-model scored this sweep (shadow or blended)
    ml_model_id: str | None = None

    def summary(self) -> str:
        timing = ", ".join(f"{k} {v:.1f}s" for k, v in self.engine_timings.items())
        skipped = (" · skipped: " + ", ".join(f"{k} ({why})" for k, why
                                              in self.skipped_engines)
                   if self.skipped_engines else "")
        return (f"sweep {self.run_id}: {self.symbols_ok}/{self.symbols_total} "
                f"symbols in {self.duration_s:.1f}s ({timing})"
                f"{skipped} · {len(self.failures)} symbol failures")


class SweepCancelled(Exception):
    pass


class UniverseSweep:
    def __init__(self, config: IntelConfig,
                 engines: tuple[FeatureEngine, ...] | None = None,
                 pit: PointInTimeStore | None = None,
                 clock: Clock | None = None,
                 ml_model=None):
        self._config = config
        self._engines = engines
        self._pit = pit
        self._clock = clock or SystemClock()
        #: an app.intel.scoring.ml.model.MetaModel, or None. With a model,
        #: every sweep scores it in SHADOW (persisted, never user-facing);
        #: cards blend only when scoring.ml_blend_weight > 0 (D6).
        self._ml_model = ml_model

    # ---- engine selection -------------------------------------------------------

    def enabled_engines(self) -> tuple[FeatureEngine, ...]:
        """Registry order IS the topological order until an engine declares
        a dependency. Config filters: `enabled` empty = all, minus
        `disabled` — the acceptance lever for turning a pillar off without
        touching code."""
        pool = self._engines if self._engines is not None \
            else feature_registry.engines()
        enabled = self._config.engines.enabled
        disabled = set(self._config.engines.disabled)
        out = []
        for engine in pool:
            if enabled and engine.key not in enabled:
                continue
            if engine.key in disabled:
                continue
            out.append(engine)
        return tuple(out)

    # ---- the pass -----------------------------------------------------------------

    def run(self, bars: Mapping[str, pd.DataFrame], *,
            benchmark_close: pd.Series | None = None,
            sector_by_symbol: Mapping[str, str] | None = None,
            news_signals: Mapping[str, list] | None = None,
            fundamentals: Mapping[str, dict] | None = None,
            earnings: Mapping[str, dict] | None = None,
            insider: Mapping[str, dict] | None = None,
            options: Mapping[str, dict] | None = None,
            sector_etf_close: Mapping[str, pd.Series] | None = None,
            as_of: pd.Timestamp | None = None,
            progress: ProgressFn | None = None,
            cancel: CancelFn | None = None,
            ) -> tuple[pd.DataFrame, list[ScoreCard], SweepReport]:
        started = time.perf_counter()
        as_of = as_of if as_of is not None else pd.Timestamp(self._clock.today())
        run_id = f"sweep-{as_of.date().isoformat()}-{uuid.uuid4().hex[:8]}"
        ctx = SweepContext(as_of=as_of, benchmark_close=benchmark_close,
                           sector_by_symbol=sector_by_symbol,
                           news_signals=news_signals,
                           fundamentals=fundamentals, earnings=earnings,
                           insider=insider, options=options,
                           sector_etf_close=sector_etf_close)

        engines = self.enabled_engines()
        frames: list[tuple[str, pd.DataFrame]] = []
        failures: list[FailureRecord] = []
        timings: dict[str, float] = {}
        memo: dict[str, dict] = {}
        skipped: list[tuple[str, str]] = []

        for done, engine in enumerate(engines):
            if cancel is not None and cancel():
                raise SweepCancelled(run_id)
            if progress is not None:
                progress(done, len(engines) + 1, f"Engine {engine.key}…")
            t0 = time.perf_counter()
            try:
                result = engine.compute(ctx, bars)
            except Exception as exc:  # noqa: BLE001 — a sweep never aborts (D9)
                log.exception("engine %s failed wholesale", engine.key)
                skipped.append((engine.key, f"{type(exc).__name__}: {exc}"))
                continue
            if result.df.empty and bars:
                # Ran fine but had nothing to say (no payload/coverage) —
                # visible as a skip, not silently absent (acceptance rule).
                skipped.append((engine.key, "no data payload/coverage"))
                continue
            timings[engine.key] = time.perf_counter() - t0
            if hasattr(engine, "cache_info"):
                memo[engine.key] = dict(engine.cache_info)
            frames.append((engine.key, result.df))
            failures.extend(result.failures)

        features = (frames[0][1].join([f for _k, f in frames[1:]], how="outer")
                    if frames else pd.DataFrame())

        if progress is not None:
            progress(len(engines), len(engines) + 1, "Scoring…")
        scorer = CompositeScorer(self._config, feature_registry.all_specs())
        cards = scorer.score(features, as_of=as_of)

        ml_probs = None
        if self._ml_model is not None and not features.empty:
            try:
                ml_probs = self._ml_model.predict_proba(features)
            except Exception:  # noqa: BLE001 — shadow scoring never sinks a sweep
                log.exception("meta-model shadow scoring failed")
        blend_w = self._config.scoring.ml_blend_weight
        if ml_probs is not None and blend_w > 0:
            from app.intel.scoring.ml.model import blend_cards
            cards = blend_cards(cards, ml_probs, self._ml_model, blend_w,
                                features)

        if self._pit is not None and not features.empty:
            for engine_key, frame_obj in frames:
                self._pit.append(frame_obj, dataset="features",
                                 as_of=as_of, key=engine_key)
            scores = pd.DataFrame([c.to_row() for c in cards],
                                  index=pd.Index([c.symbol for c in cards],
                                                 name="symbol"))
            self._pit.append(scores, dataset="scores", as_of=as_of,
                             key="composite")
            if ml_probs is not None:
                shadow = pd.DataFrame(
                    {"ml_prob": ml_probs,
                     "ml_score": ml_probs * 100.0}).astype("float32")
                shadow.index.name = "symbol"
                self._pit.append(shadow, dataset="scores", as_of=as_of,
                                 key="ml_shadow")

        report = SweepReport(
            run_id=run_id,
            as_of=str(as_of),
            symbols_total=len(bars),
            symbols_ok=int(features.notna().any(axis=1).sum()) if not features.empty else 0,
            duration_s=time.perf_counter() - started,
            engine_timings=timings,
            engine_memo=memo,
            skipped_engines=tuple(skipped),
            failures=tuple(failures),
            ml_model_id=(self._ml_model.model_id
                         if self._ml_model is not None and ml_probs is not None
                         else None),
        )
        log.info(report.summary())
        return features, cards, report
