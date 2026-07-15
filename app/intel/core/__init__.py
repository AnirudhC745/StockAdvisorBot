"""Core layer: types, config, errors, logging, registry, clock.

Depends on nothing above it. Stdlib-only except where noted (config touches
pathlib/tomllib; nothing here imports pandas, Qt, or network clients).
"""
