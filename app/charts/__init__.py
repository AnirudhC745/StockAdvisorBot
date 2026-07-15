"""Charting engine: indicator registry, pyqtgraph candlestick item, time axis.

The registry (registry.py) is the single source of truth for every indicator —
built-in ones wrap app/screener/indicators.py, and (from Phase 2) user-defined
ones compile a step pipeline — so the chart's toggle/render layer treats them
identically.
"""
