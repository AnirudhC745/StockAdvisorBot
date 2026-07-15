"""Feature-layer contracts (ARCHITECTURE.md §7): FeatureSpec, FeatureFrame,
SweepContext, FeatureEngine.

An engine is a pure batch computation: (context, bars-by-symbol) -> one
FeatureFrame whose float32 columns are exactly its declared specs. No
network inside compute() — data arrives via the context/bars; fetching is
the orchestration layer's job. Per-symbol failures become FailureRecords
riding on the frame (D9), never raised across the layer boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from app.intel.core.errors import FailureRecord
from app.intel.core.types import Capability, Pillar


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
