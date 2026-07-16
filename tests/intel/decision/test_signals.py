"""SignalPolicy state-machine gates: hysteresis dead band, persistence
requirement, JSON-able state round-trips, missing-data neutrality."""

import json

import pandas as pd
import pytest

from app.intel.decision.signals import SignalPolicy

AS_OF = pd.Timestamp("2026-07-10")


def run_sequence(policy, scores_per_step, symbol="AAPL"):
    states: dict = {}
    fired = []
    for score in scores_per_step:
        ideas, states = policy.evaluate({symbol: score}, states, AS_OF)
        fired.append([(i.side, i.score) for i in ideas])
    return fired, states


def test_persistence_requirement():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=2)
    fired, states = run_sequence(policy, [85.0])
    assert fired == [[]]                                # one sweep isn't enough
    fired, states = run_sequence(policy, [85.0, 84.0])
    assert fired == [[], [("enter", 84.0)]]
    assert states["AAPL"]["position"] == "in"


def test_streak_resets_on_dip_below_enter():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=2)
    fired, _ = run_sequence(policy, [85.0, 79.0, 85.0])
    assert fired == [[], [], []]                        # streak broke at step 2


def test_hysteresis_dead_band_holds():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=1)
    fired, states = run_sequence(policy, [85.0, 75.0, 74.0, 76.0])
    assert fired[0] == [("enter", 85.0)]
    assert fired[1:] == [[], [], []]                    # 70 < s < 80: hold
    assert states["AAPL"]["position"] == "in"


def test_exit_fires_at_or_below_exit_score():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=1)
    fired, states = run_sequence(policy, [85.0, 70.0])
    assert fired[1] == [("exit", 70.0)]
    assert states["AAPL"]["position"] == "out"


def test_reentry_needs_fresh_streak():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=2)
    fired, _ = run_sequence(policy, [85.0, 85.0, 65.0, 85.0, 85.0])
    assert fired[1] == [("enter", 85.0)]
    assert fired[2] == [("exit", 65.0)]
    assert fired[3] == []
    assert fired[4] == [("enter", 85.0)]


def test_missing_or_nan_score_is_not_an_exit():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=1)
    _, states = run_sequence(policy, [85.0])
    ideas, states = policy.evaluate({}, states, AS_OF)          # symbol absent
    assert ideas == [] and states["AAPL"]["position"] == "in"
    ideas, states = policy.evaluate({"AAPL": float("nan")}, states, AS_OF)
    assert ideas == [] and states["AAPL"]["position"] == "in"


def test_states_are_json_roundtrippable():
    policy = SignalPolicy(min_persistence=2)
    _, states = run_sequence(policy, [85.0])
    revived = json.loads(json.dumps(states))
    ideas, _ = policy.evaluate({"AAPL": 85.0}, revived, AS_OF)
    assert [i.side for i in ideas] == ["enter"]         # streak survived the trip


def test_conviction_and_summary():
    policy = SignalPolicy(enter_score=80, exit_score=70, min_persistence=1)
    ideas, _ = policy.evaluate({"NVDA": 90.0}, {}, AS_OF)
    idea = ideas[0]
    assert idea.conviction == pytest.approx(0.5)        # (90-80)/(100-80)
    assert "NVDA" in idea.summary and "90" in idea.summary


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        SignalPolicy(enter_score=70, exit_score=70)
    with pytest.raises(ValueError):
        SignalPolicy(min_persistence=0)


def test_evaluate_never_mutates_input_states():
    policy = SignalPolicy(min_persistence=1)
    states = {"AAPL": {"position": "out", "streak": 0}}
    policy.evaluate({"AAPL": 90.0}, states, AS_OF)
    assert states == {"AAPL": {"position": "out", "streak": 0}}
