"""Data layer: providers (capability-gated), bar store, caches, PIT store,
universe. Depends only on intel.core. Never imports Qt or app.ui; the two
legacy wraps (universe loader, Finnhub news fetch) are lazy imports inside
methods so they stay out of this package's static import graph.
"""
