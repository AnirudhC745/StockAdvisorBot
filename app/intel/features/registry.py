"""Engine registry — the plugin seam (ARCHITECTURE.md D5/§14).

Engines self-register at import via @register_engine (an INSTANCE per
process, so in-process memoization lives exactly one engine-lifetime).
Feature keys must be globally unique across engines: downstream joins put
every pillar in one wide frame, so a collision is a config error at import
time, not a silent overwrite at sweep time.
"""

from __future__ import annotations

from app.intel.core.errors import RegistryError
from app.intel.core.registry import Registry
from app.intel.features.base import FeatureEngine, FeatureSpec

engine_registry: Registry[FeatureEngine] = Registry("feature engine")


def register_engine(cls: type[FeatureEngine]) -> type[FeatureEngine]:
    """Class decorator: instantiate with defaults and register under cls.key."""
    instance = cls()
    duplicates = _spec_collisions(instance)
    if duplicates:
        raise RegistryError(
            f"feature engine {instance.key!r} redefines feature key(s) "
            f"{sorted(duplicates)} already owned by another engine")
    engine_registry.register(instance.key, instance)
    return cls


def _spec_collisions(candidate: FeatureEngine) -> set[str]:
    mine = {spec.key for spec in candidate.specs()}
    taken: set[str] = set()
    for engine in engine_registry.values():
        taken |= {spec.key for spec in engine.specs()}
    return mine & taken


def engines() -> tuple[FeatureEngine, ...]:
    return engine_registry.values()


def all_specs() -> dict[str, FeatureSpec]:
    """Every registered feature key -> its spec, across all engines."""
    out: dict[str, FeatureSpec] = {}
    for engine in engine_registry.values():
        for spec in engine.specs():
            out[spec.key] = spec
    return out
