"""Feature layer: pillar engines producing FeatureFrames from bars.

`ta` holds the pure indicator primitives (THE single implementation of
sma/ema/rsi/macd/... — legacy modules re-export from here); `base` the
engine contracts; `registry` the engine registry; one module per pillar
engine (technical now, the rest per ROADMAP.md M4-M12).
"""
