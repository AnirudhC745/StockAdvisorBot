"""Layered, frozen configuration (ARCHITECTURE.md D10).

Precedence: dataclass defaults  <  TOML file  <  explicit overrides.
Validation happens once, at load, and reports EVERY violation in a single
ConfigError. The result is a frozen dataclass tree passed explicitly from the
composition root — there is no module-level "current config".

The UI Settings tab and legacy state.json settings are bridged by later
milestones; this module owns only the platform's own knobs.
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from app.intel.core.errors import ConfigError
from app.intel.core.types import Pillar

CONFIG_FILENAME = "intel.toml"

#: Default pillar weights (sum to 100 for readability; the scorer
#: renormalizes over whichever pillars actually produced values).
DEFAULT_PILLAR_WEIGHTS: tuple[tuple[str, float], ...] = (
    (Pillar.TECHNICAL.value, 20.0),
    (Pillar.STRUCTURE.value, 10.0),
    (Pillar.TREND_RS.value, 15.0),
    (Pillar.VOLUME.value, 10.0),
    (Pillar.PATTERNS.value, 5.0),
    (Pillar.NEWS.value, 10.0),
    (Pillar.FUNDAMENTALS.value, 15.0),
    (Pillar.EARNINGS.value, 5.0),
    (Pillar.INSIDER.value, 3.0),
    (Pillar.OPTIONS.value, 2.0),
    (Pillar.MACRO.value, 5.0),
)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DataConfig:
    shard_count: int = 32
    bars_fresh_seconds: float = 900.0          # trust window for cached bars
    fundamentals_ttl_seconds: float = 86_400.0
    news_ttl_seconds: float = 300.0
    profile_ttl_seconds: float = 604_800.0     # 7 days
    providers: tuple[str, ...] = ("yfinance", "finnhub")

    def validate(self) -> list[str]:
        problems = []
        if self.shard_count < 1:
            problems.append("data.shard_count must be >= 1")
        for name in ("bars_fresh_seconds", "fundamentals_ttl_seconds",
                     "news_ttl_seconds", "profile_ttl_seconds"):
            if getattr(self, name) <= 0:
                problems.append(f"data.{name} must be > 0")
        if not self.providers:
            problems.append("data.providers must not be empty")
        return problems


@dataclass(frozen=True)
class EnginesConfig:
    #: empty tuple = every registered engine runs (minus `disabled`).
    enabled: tuple[str, ...] = ()
    disabled: tuple[str, ...] = ()

    def validate(self) -> list[str]:
        overlap = set(self.enabled) & set(self.disabled)
        if overlap:
            return [f"engines.enabled and engines.disabled overlap: {sorted(overlap)}"]
        return []


@dataclass(frozen=True)
class ScoringConfig:
    pillar_weights: tuple[tuple[str, float], ...] = DEFAULT_PILLAR_WEIGHTS
    winsor_quantile: float = 0.02   # cross-sectional winsorization per tail
    ml_blend_weight: float = 0.0    # meta-model share of the final score (M14)

    def weights(self) -> dict[str, float]:
        return dict(self.pillar_weights)

    def validate(self) -> list[str]:
        problems = []
        known = {p.value for p in Pillar}
        seen: set[str] = set()
        for name, weight in self.pillar_weights:
            if name not in known:
                problems.append(f"scoring.pillar_weights: unknown pillar {name!r}")
            if name in seen:
                problems.append(f"scoring.pillar_weights: duplicate pillar {name!r}")
            seen.add(name)
            if weight < 0:
                problems.append(f"scoring.pillar_weights[{name}] must be >= 0 (got {weight})")
        if not (0.0 <= self.winsor_quantile <= 0.25):
            problems.append("scoring.winsor_quantile must be in [0, 0.25]")
        if not (0.0 <= self.ml_blend_weight <= 1.0):
            problems.append("scoring.ml_blend_weight must be in [0, 1]")
        return problems


@dataclass(frozen=True)
class DecisionConfig:
    enter_score: float = 80.0     # trigger threshold (hysteresis high)
    exit_score: float = 70.0      # release threshold (hysteresis low)
    min_persistence: int = 2      # consecutive sweeps above threshold to fire

    def validate(self) -> list[str]:
        problems = []
        if not (0.0 <= self.exit_score < self.enter_score <= 100.0):
            problems.append(
                "decision: require 0 <= exit_score < enter_score <= 100 "
                f"(got exit={self.exit_score}, enter={self.enter_score})")
        if self.min_persistence < 1:
            problems.append("decision.min_persistence must be >= 1")
        return problems


@dataclass(frozen=True)
class RiskConfig:
    """Paper risk engine (M16). Sizes positions off ATR distance and gates
    entries behind named, explainable constraints — never touches real
    holdings."""

    risk_per_trade_pct: float = 0.5    # equity % lost if the ATR stop hits
    atr_stop_multiple: float = 2.0     # stop distance in ATRs
    max_position_pct: float = 10.0     # single-position equity cap
    max_sector_pct: float = 25.0       # per-sector concentration cap
    max_positions: int = 10
    max_gross_exposure_pct: float = 100.0   # no leverage by default
    max_pairwise_corr: float = 0.85    # candidate vs any held symbol
    corr_lookback_bars: int = 60
    drawdown_brake_pct: float = 10.0   # halt NEW entries past this drawdown

    def validate(self) -> list[str]:
        problems = []
        if not (0.0 < self.risk_per_trade_pct <= 5.0):
            problems.append("risk.risk_per_trade_pct must be in (0, 5]")
        if self.atr_stop_multiple <= 0:
            problems.append("risk.atr_stop_multiple must be > 0")
        if not (0.0 < self.max_position_pct <= 100.0):
            problems.append("risk.max_position_pct must be in (0, 100]")
        if not (0.0 < self.max_sector_pct <= 100.0):
            problems.append("risk.max_sector_pct must be in (0, 100]")
        if self.max_positions < 1:
            problems.append("risk.max_positions must be >= 1")
        if self.max_gross_exposure_pct <= 0:
            problems.append("risk.max_gross_exposure_pct must be > 0")
        if not (0.0 < self.max_pairwise_corr <= 1.0):
            problems.append("risk.max_pairwise_corr must be in (0, 1]")
        if self.corr_lookback_bars < 10:
            problems.append("risk.corr_lookback_bars must be >= 10")
        if self.drawdown_brake_pct <= 0:
            problems.append("risk.drawdown_brake_pct must be > 0")
        return problems


@dataclass(frozen=True)
class RuntimeConfig:
    max_workers: int = 0          # 0 = auto (cores - 2, min 1)
    parallel: bool = True
    log_json: bool = False

    def resolved_workers(self) -> int:
        if self.max_workers > 0:
            return self.max_workers
        import os
        return max(1, (os.cpu_count() or 2) - 2)

    def validate(self) -> list[str]:
        if self.max_workers < 0:
            return ["runtime.max_workers must be >= 0 (0 = auto)"]
        return []


@dataclass(frozen=True)
class IntelConfig:
    data: DataConfig = field(default_factory=DataConfig)
    engines: EnginesConfig = field(default_factory=EnginesConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self) -> list[str]:
        problems: list[str] = []
        for section in fields(self):
            problems.extend(getattr(self, section.name).validate())
        return problems


_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "engines": EnginesConfig,
    "scoring": ScoringConfig,
    "decision": DecisionConfig,
    "risk": RiskConfig,
    "runtime": RuntimeConfig,
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def default_config_path() -> Path:
    """intel.toml beside the app's existing state, so a user backing up
    app-support gets the platform config too."""
    from app.storage import APP_SUPPORT_DIR  # lazy: keeps core import graph thin
    return APP_SUPPORT_DIR / "intel" / CONFIG_FILENAME


def _coerce(section: str, name: str, expected: Any, value: Any, problems: list[str]) -> Any:
    """Best-effort TOML-value -> field-type coercion; records a violation on
    mismatch and returns None (the default is kept in that case)."""
    if expected is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if expected is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if expected is bool and isinstance(value, bool):
        return value
    if expected is tuple:
        if isinstance(value, list):
            return tuple(value)
        if isinstance(value, dict):  # e.g. [scoring.pillar_weights] tables
            return tuple((str(k), float(v)) for k, v in value.items())
    problems.append(f"{section}.{name}: expected {expected.__name__}, got {type(value).__name__}")
    return None


def _build_section(cls: type, section: str, data: Mapping[str, Any], problems: list[str]):
    known = {f.name: f for f in fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            problems.append(f"unknown key {section}.{key}")
            continue
        default = getattr(cls(), key)
        expected = type(default) if not isinstance(default, tuple) else tuple
        coerced = _coerce(section, key, expected, value, problems)
        if coerced is not None:
            kwargs[key] = coerced
    return cls(**kwargs)


def _deep_merge(base: dict, overlay: Mapping) -> dict:
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> IntelConfig:
    """Load defaults <- TOML file (if it exists) <- overrides, validating
    everything and raising a single ConfigError listing all problems.

    `path=None` uses default_config_path(); a missing file is not an error
    (defaults apply)."""
    problems: list[str] = []

    raw: dict[str, Any] = {}
    file_path = path if path is not None else default_config_path()
    if file_path.exists():
        try:
            with open(file_path, "rb") as fh:
                raw = tomllib.load(fh)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError([f"cannot read {file_path}: {exc}"]) from exc
    if overrides:
        raw = _deep_merge(raw, overrides)

    for key in raw:
        if key not in _SECTIONS:
            problems.append(f"unknown section [{key}]")

    sections = {
        name: _build_section(cls, name, raw.get(name, {}), problems)
        for name, cls in _SECTIONS.items()
    }
    config = IntelConfig(**sections)
    problems.extend(config.validate())
    if problems:
        raise ConfigError(problems)
    return config


# --------------------------------------------------------------------------
# Default template (first-run file; kept loadable — a test guards drift)
# --------------------------------------------------------------------------

DEFAULT_TEMPLATE = """\
# Stonks intelligence platform configuration.
# Delete any line to fall back to the built-in default.

[data]
shard_count = 32
bars_fresh_seconds = 900.0          # cached bars younger than this are trusted
fundamentals_ttl_seconds = 86400.0
news_ttl_seconds = 300.0
profile_ttl_seconds = 604800.0
providers = ["yfinance", "finnhub"]

[engines]
enabled = []                        # empty = all registered engines
disabled = []

[scoring]
winsor_quantile = 0.02              # cross-sectional winsorization per tail
ml_blend_weight = 0.0               # meta-model share of the final score

[scoring.pillar_weights]            # renormalized over pillars that produced values
technical = 20.0
structure = 10.0
trend_rs = 15.0
volume = 10.0
patterns = 5.0
news = 10.0
fundamentals = 15.0
earnings = 5.0
insider = 3.0
options = 2.0
macro = 5.0

[decision]
enter_score = 80.0                  # idea triggers at/above this (with persistence)
exit_score = 70.0                   # and releases below this (hysteresis)
min_persistence = 2

[risk]                              # paper risk engine — never touches real holdings
risk_per_trade_pct = 0.5            # equity % lost if the ATR stop hits
atr_stop_multiple = 2.0
max_position_pct = 10.0
max_sector_pct = 25.0
max_positions = 10
max_gross_exposure_pct = 100.0
max_pairwise_corr = 0.85
corr_lookback_bars = 60
drawdown_brake_pct = 10.0

[runtime]
max_workers = 0                     # 0 = auto (cpu cores - 2)
parallel = true
log_json = false
"""


def write_default_template(path: Path) -> None:
    """Write the commented default config. Refuses to overwrite an existing
    file — user edits are never clobbered."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_TEMPLATE, encoding="utf-8")
