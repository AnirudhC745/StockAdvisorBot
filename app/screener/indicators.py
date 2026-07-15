"""Technical-indicator engine — now a strangler shim (platform Milestone 3).

The implementation moved verbatim to app/intel/features/ta.py (series
primitives) and app/intel/features/technical.py (snapshot + score). Golden
fixtures pinned before the move prove outputs are bit-identical. This module
keeps the original import surface working:

    from app.screener import indicators as ind
    ind.ema / ind.macd / ind.atr / ... / ind.snapshot / ind.BOOL_COLUMNS

New code should import from app.intel.features directly.
"""

from app.intel.features.ta import (  # noqa: F401  (re-exports)
    TRADING_YEAR,
    adx,
    atr,
    beta_vs,
    bollinger,
    cci,
    donchian,
    ema,
    ichimoku,
    keltner,
    macd,
    max_drawdown_pct,
    obv,
    rolling_vwap,
    stochastic,
    true_range,
    williams_r,
)
from app.intel.features.ta import rsi as rsi_series  # noqa: F401
from app.intel.features.ta import sma as sma_series  # noqa: F401
from app.intel.features.technical import (  # noqa: F401
    BOOL_COLUMNS,
    snapshot,
    technical_score,
)
