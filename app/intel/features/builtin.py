"""Built-in engine loader (ARCHITECTURE.md §14 plugin model, step 1).

Importing this module populates the engine registry with every built-in
pillar. Anything that consumes the registry as a whole — the sweep, the
scorer's spec lookup, a future plugins directory scan — imports this first;
individual engine modules remain importable on their own for tests.
"""

from app.intel.features import (  # noqa: F401  (imports ARE the registration)
    earnings,
    fundamentals,
    insider,
    macro,
    news,
    options,
    patterns,
    structure,
    technical,
    trend_rs,
    volume,
)

from app.intel.features.registry import engine_registry


def load() -> tuple[str, ...]:
    """Idempotent explicit hook; returns the registered engine keys."""
    return engine_registry.keys()
