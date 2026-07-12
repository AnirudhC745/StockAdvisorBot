"""Backtesting engine: replay the app's signal strategies over history.

Design contract shared by every module in this package:

  NO LOOK-AHEAD. A decision made on day T may only consume information that
  existed on day T: indicator values from candles <= T, news published before
  that day's market close, and orders fill no earlier than the price the
  config says they fill at (next open by default). Analyst targets have no
  free historical source, so that strategy is *skipped* with an explicit
  notice rather than silently backfilled with today's targets.

  REPRODUCIBLE. Same config + same cached data => identical trades, equity
  curve, and metrics. The only randomness lives in Monte Carlo resampling,
  which is explicitly seeded.
"""
