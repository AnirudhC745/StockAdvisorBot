"""Paper portfolio + rebalance proposals (Milestone 16).

A SEPARATE JSON store (`intel/paper_portfolio.json`) — this module never
reads or writes the app's real holdings in state.json; the paper book is
where the platform's suggestions accrue a track record before anyone
trusts them with money.

Proposals are suggestions, not orders: `propose_rebalance` turns the
day's score cards into enter/exit/blocked proposals, each carrying every
constraint verdict (binding ones name themselves — the acceptance rule),
and `new_proposals` edge-triggers them exactly like the poller's
`last_strategy_state` — a standing condition proposes ONCE, not daily.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.intel.core.config import IntelConfig
from app.intel.decision.risk import (
    ConstraintVerdict,
    atr_position_size,
    binding_names,
    check_entry_constraints,
)

log = logging.getLogger(__name__)

PAPER_FILENAME = "paper_portfolio.json"
DEFAULT_CAPITAL = 100_000.0
ATR_WINDOW = 14


@dataclass(frozen=True)
class Proposal:
    """One explainable suggestion. action: enter | exit | blocked."""

    action: str
    symbol: str
    score: float
    shares: float
    price: float
    reason: str
    constraints: tuple[ConstraintVerdict, ...] = ()
    as_of: str = ""

    @property
    def edge_key(self) -> str:
        """Identity for edge-triggering: the same standing condition never
        proposes twice in a row (date-free on purpose)."""
        return f"{self.action}:{self.symbol}"

    def explain(self) -> str:
        lines = [f"{self.action.upper()} {self.symbol} — {self.reason}"]
        for verdict in self.constraints:
            mark = "✗" if verdict.binding else "✓"
            lines.append(f"  {mark} {verdict.name}: {verdict.detail}")
        return "\n".join(lines)


class PaperPortfolioStore:
    """Atomic JSON persistence for the paper book. Layout:
    {cash, positions: {symbol: {shares, entry_price, entry_date, stop_price}},
     equity_history: [{date, equity}], last_proposed: {edge_key: date}}."""

    def __init__(self, root: Path, starting_capital: float = DEFAULT_CAPITAL):
        self.path = Path(root) / PAPER_FILENAME
        self._starting_capital = starting_capital

    def load(self) -> dict:
        if not self.path.exists():
            return {"cash": self._starting_capital, "positions": {},
                    "equity_history": [], "last_proposed": {}}
        try:
            return json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            log.exception("paper portfolio unreadable — starting fresh")
            return {"cash": self._starting_capital, "positions": {},
                    "equity_history": [], "last_proposed": {}}

    def save(self, state: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(self.path)

    # ---- paper mechanics -------------------------------------------------------

    @staticmethod
    def equity(state: dict, prices: Mapping[str, float]) -> float:
        value = float(state.get("cash", 0.0))
        for symbol, pos in state.get("positions", {}).items():
            price = prices.get(symbol)
            if price is not None and math.isfinite(price):
                value += pos["shares"] * price
            else:
                value += pos["shares"] * pos.get("entry_price", 0.0)
        return value

    def record_snapshot(self, state: dict, prices: Mapping[str, float],
                        as_of: str) -> dict:
        """Append today's mark-to-market equity (idempotent per day)."""
        history = [row for row in state.get("equity_history", [])
                   if row.get("date") != as_of]
        history.append({"date": as_of,
                        "equity": round(self.equity(state, prices), 2)})
        history.sort(key=lambda row: row["date"])
        state["equity_history"] = history
        return state

    def apply(self, state: dict, proposal: Proposal) -> dict:
        """Paper-fill an enter/exit proposal at its stated price. Blocked
        proposals are advice, not fills."""
        if proposal.action == "enter" and proposal.shares > 0:
            cost = proposal.shares * proposal.price
            if cost <= state.get("cash", 0.0):
                state["cash"] = state["cash"] - cost
                state["positions"][proposal.symbol] = {
                    "shares": proposal.shares,
                    "entry_price": proposal.price,
                    "entry_date": proposal.as_of,
                }
        elif proposal.action == "exit":
            pos = state["positions"].pop(proposal.symbol, None)
            if pos is not None:
                state["cash"] = state.get("cash", 0.0) + \
                    pos["shares"] * proposal.price
        return state


# --------------------------------------------------------------------------
# Proposal generation
# --------------------------------------------------------------------------

def propose_rebalance(config: IntelConfig, state: dict,
                      scores: Mapping[str, float],
                      bars: Mapping[str, pd.DataFrame], *,
                      sector_by_symbol: Mapping[str, str] | None = None,
                      as_of: str = "") -> list[Proposal]:
    """Scores + paper book -> explainable suggestions. Entries need the
    decision threshold AND every risk constraint; a candidate blocked by a
    binding constraint is surfaced as action='blocked' with the names."""
    positions = state.get("positions", {})
    prices = _last_prices(bars)
    equity = PaperPortfolioStore.equity(state, prices)
    position_values = {s: p["shares"] * prices.get(s, p.get("entry_price", 0))
                       for s, p in positions.items()}
    returns = {s: frame["Close"].pct_change() for s, frame in bars.items()
               if "Close" in frame}
    curve = pd.Series({pd.Timestamp(row["date"]): row["equity"]
                       for row in state.get("equity_history", [])}).sort_index()

    proposals: list[Proposal] = []

    # Exits first: held names whose score released the hysteresis low.
    for symbol, pos in positions.items():
        score = scores.get(symbol)
        if score is not None and score <= config.decision.exit_score:
            proposals.append(Proposal(
                action="exit", symbol=symbol, score=float(score),
                shares=float(pos["shares"]), price=prices.get(symbol, 0.0),
                reason=f"score {score:.1f} ≤ exit "
                       f"{config.decision.exit_score:g}", as_of=as_of))

    # Entries: strongest first, constraints rule.
    candidates = sorted(
        ((s, v) for s, v in scores.items()
         if s not in positions and v is not None
         and v >= config.decision.enter_score),
        key=lambda kv: kv[1], reverse=True)
    for symbol, score in candidates:
        frame = bars.get(symbol)
        price = prices.get(symbol)
        if frame is None or price is None:
            continue
        atr_value = _last_atr(frame)
        sized = atr_position_size(config.risk, symbol, equity, price,
                                  atr_value)
        if sized.shares <= 0:
            proposals.append(Proposal(
                action="blocked", symbol=symbol, score=float(score),
                shares=0.0, price=price, reason=sized.reason, as_of=as_of))
            continue
        verdicts = check_entry_constraints(
            config.risk, sized, equity=equity,
            position_values=position_values,
            sector_by_symbol=sector_by_symbol,
            candidate_sector=(sector_by_symbol or {}).get(symbol),
            returns=returns, equity_curve=curve if len(curve) else None)
        blocking = binding_names(verdicts)
        if blocking:
            proposals.append(Proposal(
                action="blocked", symbol=symbol, score=float(score),
                shares=0.0, price=price,
                reason="blocked by " + ", ".join(blocking),
                constraints=verdicts, as_of=as_of))
        else:
            proposals.append(Proposal(
                action="enter", symbol=symbol, score=float(score),
                shares=round(sized.shares, 4), price=price,
                reason=f"score {score:.1f} ≥ enter "
                       f"{config.decision.enter_score:g} · {sized.reason}",
                constraints=verdicts, as_of=as_of))
            # Later candidates must see this one as committed.
            position_values[symbol] = sized.dollars

    return proposals


def new_proposals(store: PaperPortfolioStore, state: dict,
                  proposals: list[Proposal], as_of: str) -> list[Proposal]:
    """Edge-trigger: only proposals whose edge_key wasn't already surfaced
    on the previous run pass through; the memory updates to exactly the
    keys standing TODAY (a condition that lapses and re-fires proposes
    again — same semantics as last_strategy_state)."""
    seen = state.get("last_proposed", {})
    fresh = [p for p in proposals if p.edge_key not in seen]
    state["last_proposed"] = {p.edge_key: as_of for p in proposals}
    store.save(state)
    return fresh


def _last_prices(bars: Mapping[str, pd.DataFrame]) -> dict[str, float]:
    out = {}
    for symbol, frame in bars.items():
        try:
            value = float(frame["Close"].iloc[-1])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            out[symbol] = value
    return out


def _last_atr(frame: pd.DataFrame) -> float:
    from app.intel.features.ta import atr as atr_series
    try:
        value = float(atr_series(frame, ATR_WINDOW).iloc[-1])
    except Exception:  # noqa: BLE001 — unknown ATR = unknown risk (fails closed)
        return math.nan
    return value
