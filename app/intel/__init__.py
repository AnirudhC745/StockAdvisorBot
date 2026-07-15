"""app.intel — the market-intelligence platform core.

UI-independent by contract: nothing under this package may import PySide6,
pyqtgraph, or app.ui (enforced by tests/intel/test_layer_purity.py). The
desktop app consumes this package through read-only facades; the package
never reaches back up into the app.

Layering (arrows may only point downward — see docs/architecture/ARCHITECTURE.md):

    core <- data <- features <- scoring <- decision
    orchestration coordinates; reports/delivery consume.
"""

from app.intel.core.config import IntelConfig, load_config
from app.intel.core.errors import FailureRecord, IntelError
from app.intel.core.types import Capability, Pillar, Timeframe

__all__ = [
    "Capability",
    "FailureRecord",
    "IntelConfig",
    "IntelError",
    "Pillar",
    "Timeframe",
    "load_config",
]
