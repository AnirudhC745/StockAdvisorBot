"""Foundational value types shared by every intel layer.

Closed vocabularies are enums; open identifiers are type aliases. Nothing in
this module may grow behavior beyond simple classification helpers — types
carry no I/O, no config, no state.
"""

from __future__ import annotations

from enum import Flag, StrEnum, auto
from typing import TypeAlias

#: A ticker symbol as normalized by the universe service (upper-case).
Symbol: TypeAlias = str

#: Identifier binding one sweep's logs, report, and store partitions together.
RunId: TypeAlias = str


class Pillar(StrEnum):
    """The analytical pillars. One FeatureEngine serves exactly one pillar;
    scoring weights are keyed by these values (they appear in intel.toml)."""

    TECHNICAL = "technical"
    STRUCTURE = "structure"
    TREND_RS = "trend_rs"
    VOLUME = "volume"
    PATTERNS = "patterns"
    NEWS = "news"
    FUNDAMENTALS = "fundamentals"
    EARNINGS = "earnings"
    INSIDER = "insider"
    OPTIONS = "options"
    MACRO = "macro"


class Timeframe(StrEnum):
    """Bar granularities the platform computes on. Values are the provider-
    facing interval strings (yfinance convention, the app's house style)."""

    DAILY = "1d"
    WEEKLY = "1wk"


class Capability(Flag):
    """What a data provider can supply. Engines declare the capabilities they
    require; the sweep skips (visibly) any engine whose requirements the
    configured providers cannot jointly satisfy. Missing data is NaN with
    provenance — never fabricated."""

    NONE = 0
    DAILY_BARS = auto()
    INTRADAY_BARS = auto()
    PROFILES = auto()
    FUNDAMENTALS = auto()
    NEWS = auto()
    EARNINGS = auto()
    INSIDER = auto()
    OPTIONS_CHAIN = auto()
    MACRO_SERIES = auto()

    def missing_from(self, available: "Capability") -> "Capability":
        """The subset of this requirement set absent from `available`."""
        return self & ~available
