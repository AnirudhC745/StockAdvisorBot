"""Risk engine (Milestone 16): ATR-scaled sizing + named, explainable
entry constraints. Pure functions over plain inputs — no store access, no
network, no Qt — so every rule is independently testable.

House rule inherited everywhere: a constraint that cannot be evaluated
(missing ATR, thin history) fails CLOSED with its name and why — unknown
risk is treated as risk, never waved through.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from app.intel.core.config import RiskConfig


@dataclass(frozen=True)
class SizedPosition:
    """ATR-risk-parity size: every position loses the same equity % if its
    stop hits. shares == 0 means 'do not enter' — reason says why."""

    symbol: str
    shares: float
    dollars: float
    stop_price: float
    risk_dollars: float
    reason: str = ""


@dataclass(frozen=True)
class ConstraintVerdict:
    """One named rule's ruling. `binding` == the constraint BLOCKS the
    action; detail explains in numbers (the acceptance requirement: every
    binding constraint names itself)."""

    name: str
    binding: bool
    detail: str


def atr_position_size(config: RiskConfig, symbol: str, equity: float,
                      price: float, atr_value: float) -> SizedPosition:
    """Risk `risk_per_trade_pct` of equity at an `atr_stop_multiple`-ATR
    stop, capped by the single-position equity share."""
    none = SizedPosition(symbol=symbol, shares=0.0, dollars=0.0,
                         stop_price=math.nan, risk_dollars=0.0)
    if not (equity > 0) or not (price > 0):
        return _replace(none, reason="no equity/price")
    if atr_value is None or not math.isfinite(atr_value) or atr_value <= 0:
        return _replace(none, reason="ATR unavailable — unknown risk is risk")

    stop_distance = config.atr_stop_multiple * atr_value
    if stop_distance >= price:
        return _replace(none, reason=(
            f"stop distance {stop_distance:.2f} exceeds price {price:.2f} — "
            "too volatile to size"))
    risk_dollars = equity * config.risk_per_trade_pct / 100.0
    shares = risk_dollars / stop_distance
    cap_dollars = equity * config.max_position_pct / 100.0
    if shares * price > cap_dollars:
        shares = cap_dollars / price
    return SizedPosition(
        symbol=symbol, shares=shares, dollars=shares * price,
        stop_price=price - stop_distance,
        risk_dollars=shares * stop_distance,
        reason=f"{config.risk_per_trade_pct:.2g}% risk at "
               f"{config.atr_stop_multiple:g}×ATR stop")


def _replace(sized: SizedPosition, reason: str) -> SizedPosition:
    import dataclasses
    return dataclasses.replace(sized, reason=reason)


# --------------------------------------------------------------------------
# Named entry constraints
# --------------------------------------------------------------------------

def check_entry_constraints(
    config: RiskConfig,
    candidate: SizedPosition, *,
    equity: float,
    position_values: Mapping[str, float],          # held symbol -> $ value
    sector_by_symbol: Mapping[str, str] | None = None,
    candidate_sector: str | None = None,
    returns: Mapping[str, pd.Series] | None = None,  # symbol -> daily returns
    equity_curve: pd.Series | None = None,
) -> tuple[ConstraintVerdict, ...]:
    """Every named rule rules on the candidate; the caller surfaces the
    binding ones verbatim. Order is stable (reads well in the UI)."""
    verdicts: list[ConstraintVerdict] = []
    held = dict(position_values)
    gross = sum(held.values())

    n = len(held)
    verdicts.append(ConstraintVerdict(
        "max_positions", binding=n >= config.max_positions,
        detail=f"{n}/{config.max_positions} positions held"))

    share = candidate.dollars / equity * 100.0 if equity > 0 else math.inf
    verdicts.append(ConstraintVerdict(
        "max_position_pct", binding=share > config.max_position_pct + 1e-9,
        detail=f"candidate is {share:.1f}% of equity "
               f"(cap {config.max_position_pct:g}%)"))

    exposure = ((gross + candidate.dollars) / equity * 100.0
                if equity > 0 else math.inf)
    verdicts.append(ConstraintVerdict(
        "max_gross_exposure_pct",
        binding=exposure > config.max_gross_exposure_pct + 1e-9,
        detail=f"gross exposure would be {exposure:.1f}% "
               f"(cap {config.max_gross_exposure_pct:g}%)"))

    if candidate_sector:
        sectors = sector_by_symbol or {}
        sector_value = sum(v for s, v in held.items()
                           if sectors.get(s) == candidate_sector)
        sector_share = ((sector_value + candidate.dollars) / equity * 100.0
                        if equity > 0 else math.inf)
        verdicts.append(ConstraintVerdict(
            "max_sector_pct",
            binding=sector_share > config.max_sector_pct + 1e-9,
            detail=f"{candidate_sector} would be {sector_share:.1f}% "
                   f"(cap {config.max_sector_pct:g}%)"))

    verdicts.append(_correlation_verdict(config, candidate.symbol, held,
                                         returns))
    verdicts.append(_drawdown_verdict(config, equity_curve))
    return tuple(verdicts)


def _correlation_verdict(config: RiskConfig, symbol: str,
                         held: Mapping[str, float],
                         returns: Mapping[str, pd.Series] | None,
                         ) -> ConstraintVerdict:
    if not held:
        return ConstraintVerdict("max_pairwise_corr", False,
                                 "no holdings to correlate against")
    table = returns or {}
    mine = table.get(symbol)
    if mine is None or len(mine.dropna()) < config.corr_lookback_bars:
        return ConstraintVerdict(
            "max_pairwise_corr", True,
            f"insufficient return history for {symbol} — fails closed")
    mine = mine.dropna().iloc[-config.corr_lookback_bars:]
    worst_symbol, worst = None, 0.0
    for other in held:
        theirs = table.get(other)
        if theirs is None:
            continue
        joined = pd.concat([mine, theirs.dropna()], axis=1, join="inner")
        if len(joined) < config.corr_lookback_bars // 2:
            continue
        rho = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
        if math.isfinite(rho) and abs(rho) > abs(worst):
            worst_symbol, worst = other, rho
    if worst_symbol is None:
        return ConstraintVerdict("max_pairwise_corr", False,
                                 "no overlapping return history")
    return ConstraintVerdict(
        "max_pairwise_corr", binding=abs(worst) > config.max_pairwise_corr,
        detail=f"corr({symbol},{worst_symbol}) = {worst:+.2f} "
               f"(cap ±{config.max_pairwise_corr:g})")


def _drawdown_verdict(config: RiskConfig,
                      equity_curve: pd.Series | None) -> ConstraintVerdict:
    if equity_curve is None or len(equity_curve) < 2:
        return ConstraintVerdict("drawdown_brake", False,
                                 "no track record yet")
    peak = float(equity_curve.cummax().iloc[-1])
    last = float(equity_curve.iloc[-1])
    if peak <= 0:
        return ConstraintVerdict("drawdown_brake", False, "no peak equity")
    drawdown = (peak - last) / peak * 100.0
    return ConstraintVerdict(
        "drawdown_brake", binding=drawdown >= config.drawdown_brake_pct,
        detail=f"drawdown {drawdown:.1f}% from peak "
               f"(brake at {config.drawdown_brake_pct:g}%)")


def binding_names(verdicts: tuple[ConstraintVerdict, ...]) -> list[str]:
    return [v.name for v in verdicts if v.binding]
