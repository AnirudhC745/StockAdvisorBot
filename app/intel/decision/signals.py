"""SignalPolicy — the poller's proven edge-trigger semantics, generalized
to scores with hysteresis and persistence.

Two thresholds (enter high, exit lower) create a dead band so a symbol
oscillating around one line doesn't spam alerts; `min_persistence`
consecutive qualifying evaluations are required before entering, so a
single sweep's outlier can't fire. State is a plain JSON-able dict —
{"symbol": {"position": "in"|"out", "streak": int}} — stored by the caller
(the poller keeps it in state.json, exactly like last_strategy_state).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TradeIdea:
    symbol: str
    side: str            # "enter" | "exit"
    score: float
    conviction: float    # 0..1: how far past the threshold, scaled
    as_of: str           # ISO timestamp
    summary: str         # one line, human-readable


class SignalPolicy:
    def __init__(self, enter_score: float = 80.0, exit_score: float = 70.0,
                 min_persistence: int = 2):
        if exit_score >= enter_score:
            raise ValueError("exit_score must be below enter_score (hysteresis)")
        if min_persistence < 1:
            raise ValueError("min_persistence must be >= 1")
        self.enter_score = enter_score
        self.exit_score = exit_score
        self.min_persistence = min_persistence

    def evaluate(self, scores: Mapping[str, float], states: Mapping[str, dict],
                 as_of: pd.Timestamp) -> tuple[list[TradeIdea], dict[str, dict]]:
        """One evaluation step. Returns (ideas fired NOW, updated states).
        `states` is never mutated; symbols absent from `scores` keep their
        prior state untouched (no data ≠ an exit signal)."""
        as_of_str = str(as_of)
        new_states: dict[str, dict] = {k: dict(v) for k, v in states.items()}
        ideas: list[TradeIdea] = []

        for symbol, score in scores.items():
            if score is None or not math.isfinite(score):
                continue
            state = new_states.get(symbol, {"position": "out", "streak": 0})
            position, streak = state.get("position", "out"), int(state.get("streak", 0))

            if position == "out":
                if score >= self.enter_score:
                    streak += 1
                    if streak >= self.min_persistence:
                        position, streak = "in", 0
                        conviction = min(1.0, (score - self.enter_score)
                                         / max(1.0, 100.0 - self.enter_score))
                        ideas.append(TradeIdea(
                            symbol=symbol, side="enter", score=score,
                            conviction=conviction, as_of=as_of_str,
                            summary=(f"{symbol} intel score {score:.0f} ≥ "
                                     f"{self.enter_score:.0f} for "
                                     f"{self.min_persistence} consecutive sweeps")))
                else:
                    streak = 0
            else:  # position == "in"
                if score <= self.exit_score:
                    position, streak = "out", 0
                    ideas.append(TradeIdea(
                        symbol=symbol, side="exit", score=score, conviction=1.0,
                        as_of=as_of_str,
                        summary=(f"{symbol} intel score {score:.0f} fell to/below "
                                 f"{self.exit_score:.0f}")))
                # scores inside the dead band (exit < s < enter): hold, no churn

            new_states[symbol] = {"position": position, "streak": streak}
        return ideas, new_states
