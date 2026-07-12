"""Stock screener: Finviz-style scanning of the US listed universe.

Layered so each piece is reusable and replaceable:

    universe.py    -- which tickers exist (NYSE / NASDAQ / AMEX), cached locally
    providers.py   -- data-provider abstraction; yfinance is the default backend
    indicators.py  -- reusable technical-indicator engine over OHLCV bars
    store.py       -- on-disk caches (bars, snapshot, company profiles)
    scanner.py     -- orchestrates universe -> bars -> indicators -> snapshot table
    filters.py     -- declarative filter registry + vectorized filtering
    presets.py     -- built-in and user-saved screener presets

The scanner produces one wide pandas DataFrame ("snapshot"): a row per ticker,
a column per metric. The UI filters/sorts that table; it never talks to the
network directly. Metrics a provider can't supply stay NaN and render as N/A,
and any filter over an all-NaN column disables itself automatically.
"""
