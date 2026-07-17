"""Milestone 16 gates: ATR sizing oracles (incl. fail-closed on unknown
risk), every named constraint binding in a constructed scenario, the paper
store's isolation from real holdings, explainable proposals, and
edge-triggered suggestion semantics."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.config import RiskConfig, load_config
from app.intel.decision.portfolio import (
    PaperPortfolioStore,
    Proposal,
    new_proposals,
    propose_rebalance,
)
from app.intel.decision.risk import (
    atr_position_size,
    binding_names,
    check_entry_constraints,
)

CFG = RiskConfig()
IDX = pd.date_range("2026-01-01", periods=120, freq="B")


# ---- ATR sizing ---------------------------------------------------------------------

def test_atr_sizing_oracle():
    # $100k equity, 0.5% risk = $500; ATR $2 at 2x = $4 stop -> 125 shares.
    sized = atr_position_size(CFG, "EQA", equity=100_000.0, price=50.0,
                              atr_value=2.0)
    assert sized.shares == pytest.approx(125.0)
    assert sized.stop_price == pytest.approx(46.0)
    assert sized.risk_dollars == pytest.approx(500.0)
    assert sized.dollars == pytest.approx(6250.0)


def test_position_cap_binds_before_risk_budget():
    # Tiny ATR would size huge; the 10% equity cap must clamp it.
    sized = atr_position_size(CFG, "EQA", equity=100_000.0, price=50.0,
                              atr_value=0.05)
    assert sized.dollars == pytest.approx(10_000.0)          # 10% of equity
    assert sized.risk_dollars < 500.0, "capped size risks LESS than budget"


def test_unknown_atr_fails_closed():
    for bad in (float("nan"), 0.0, -1.0, None):
        sized = atr_position_size(CFG, "EQA", 100_000.0, 50.0, bad)
        assert sized.shares == 0.0
        assert "unknown risk" in sized.reason or "ATR" in sized.reason


def test_hyper_volatile_name_is_unsizeable():
    sized = atr_position_size(CFG, "MEME", 100_000.0, 10.0, atr_value=6.0)
    assert sized.shares == 0.0 and "too volatile" in sized.reason


# ---- named constraints ---------------------------------------------------------------

def ok_candidate(symbol="NEW", dollars=5_000.0):
    from app.intel.decision.risk import SizedPosition
    return SizedPosition(symbol=symbol, shares=dollars / 50.0, dollars=dollars,
                         stop_price=46.0, risk_dollars=500.0)


def correlated_returns(n=80, seed=1):
    rng = np.random.default_rng(seed)
    base = pd.Series(rng.normal(0, 0.01, n), index=IDX[:n])
    return base


def test_each_constraint_names_itself_when_binding():
    base = correlated_returns()
    uncorrelated = pd.Series(np.random.default_rng(2).normal(0, 0.01, 80),
                             index=IDX[:80])

    # max_positions
    held = {f"H{i}": 1000.0 for i in range(10)}
    verdicts = check_entry_constraints(
        CFG, ok_candidate(), equity=100_000.0, position_values=held,
        returns={"NEW": uncorrelated})
    assert "max_positions" in binding_names(verdicts)

    # max_position_pct
    verdicts = check_entry_constraints(
        CFG, ok_candidate(dollars=15_000.0), equity=100_000.0,
        position_values={})
    assert "max_position_pct" in binding_names(verdicts)

    # max_gross_exposure_pct
    verdicts = check_entry_constraints(
        CFG, ok_candidate(), equity=100_000.0,
        position_values={"H1": 97_000.0}, returns={"NEW": uncorrelated})
    assert "max_gross_exposure_pct" in binding_names(verdicts)

    # max_sector_pct
    verdicts = check_entry_constraints(
        CFG, ok_candidate(dollars=6_000.0), equity=100_000.0,
        position_values={"H1": 20_000.0},
        sector_by_symbol={"H1": "Technology", "NEW": "Technology"},
        candidate_sector="Technology", returns={"NEW": uncorrelated})
    assert "max_sector_pct" in binding_names(verdicts)

    # max_pairwise_corr: candidate is (almost) the same series as a holding
    verdicts = check_entry_constraints(
        CFG, ok_candidate(), equity=100_000.0,
        position_values={"TWIN": 5_000.0},
        returns={"NEW": base, "TWIN": base * 1.001})
    corr = [v for v in verdicts if v.name == "max_pairwise_corr"][0]
    assert corr.binding and "TWIN" in corr.detail

    # drawdown_brake
    curve = pd.Series([100_000, 110_000, 95_000],
                      index=pd.to_datetime(["2026-01-01", "2026-02-01",
                                            "2026-03-01"]))
    verdicts = check_entry_constraints(
        CFG, ok_candidate(), equity=95_000.0, position_values={},
        equity_curve=curve)
    brake = [v for v in verdicts if v.name == "drawdown_brake"][0]
    assert brake.binding and "13.6%" in brake.detail


def test_correlation_fails_closed_without_history():
    verdicts = check_entry_constraints(
        CFG, ok_candidate(), equity=100_000.0,
        position_values={"H1": 5_000.0}, returns={})
    corr = [v for v in verdicts if v.name == "max_pairwise_corr"][0]
    assert corr.binding and "fails closed" in corr.detail


def test_clean_candidate_passes_everything():
    verdicts = check_entry_constraints(
        CFG, ok_candidate(), equity=100_000.0, position_values={})
    assert binding_names(verdicts) == []


# ---- paper store isolation + proposals ------------------------------------------------

def make_bars(closes, seed=0):
    closes = np.asarray(closes, dtype=float)
    rng = np.random.default_rng(seed)
    spread = np.abs(rng.normal(0, 0.5, len(closes))) + 0.5
    return pd.DataFrame({"Open": closes, "High": closes + spread,
                         "Low": closes - spread, "Close": closes,
                         "Volume": 1e6}, index=IDX[:len(closes)])


@pytest.fixture
def universe():
    rng = np.random.default_rng(3)
    return {f"EQ{i}": make_bars(
        np.maximum(50 + rng.normal(0, 1, 120).cumsum(), 5.0), seed=i)
        for i in range(4)}


def test_paper_store_is_isolated_and_atomic(tmp_path):
    store = PaperPortfolioStore(tmp_path / "intel")
    state = store.load()
    assert state["cash"] == 100_000.0 and state["positions"] == {}
    store.save(state)
    assert store.path.name == "paper_portfolio.json"
    assert store.path.exists()
    assert not (tmp_path / "state.json").exists(), \
        "the paper book NEVER touches the app's real state file"


def test_proposals_explain_and_paper_fills_accrue(tmp_path, universe):
    config = load_config(path=None)
    store = PaperPortfolioStore(tmp_path / "intel")
    state = store.load()
    scores = {"EQ0": 85.0, "EQ1": 92.0, "EQ2": 50.0, "EQ3": 79.9}

    proposals = propose_rebalance(config, state, scores, universe,
                                  as_of="2026-07-10")
    entered = {p.symbol: p for p in proposals if p.action == "enter"}
    assert set(entered) == {"EQ0", "EQ1"}, "only scores >= enter threshold"
    strongest = proposals[0]
    assert strongest.symbol == "EQ1", "strongest candidate proposed first"
    assert "score 92.0" in strongest.reason and "ATR stop" in strongest.reason
    assert strongest.constraints, "verdicts ride on the proposal"
    assert "✓" in strongest.explain()

    # Paper-fill both entries; equity history accrues in the paper store.
    for proposal in entered.values():
        state = store.apply(state, proposal)
    prices = {s: float(f["Close"].iloc[-1]) for s, f in universe.items()}
    state = store.record_snapshot(state, prices, "2026-07-10")
    store.save(state)
    reloaded = store.load()
    assert set(reloaded["positions"]) == {"EQ0", "EQ1"}
    assert reloaded["equity_history"][-1]["equity"] == pytest.approx(
        100_000.0, rel=0.01)

    # Now EQ1 collapses: an exit proposal appears.
    scores["EQ1"] = 60.0
    proposals = propose_rebalance(config, reloaded, scores, universe,
                                  as_of="2026-07-11")
    exits = [p for p in proposals if p.action == "exit"]
    assert [p.symbol for p in exits] == ["EQ1"]
    assert "≤ exit 70" in exits[0].reason


def test_blocked_proposal_names_its_constraint(tmp_path, universe):
    config = load_config(path=None)
    store = PaperPortfolioStore(tmp_path / "intel")
    state = store.load()
    # Fill the book to the position limit with dummy holdings.
    for i in range(10):
        state["positions"][f"H{i}"] = {"shares": 1.0, "entry_price": 100.0,
                                       "entry_date": "2026-07-01"}
    proposals = propose_rebalance(config, state, {"EQ0": 90.0}, universe,
                                  as_of="2026-07-10")
    assert proposals[0].action == "blocked"
    assert "max_positions" in proposals[0].reason
    assert "✗" in proposals[0].explain()


def test_edge_triggering_proposes_once(tmp_path, universe):
    config = load_config(path=None)
    store = PaperPortfolioStore(tmp_path / "intel")
    state = store.load()
    scores = {"EQ0": 85.0}

    first = propose_rebalance(config, state, scores, universe,
                              as_of="2026-07-10")
    fresh = new_proposals(store, state, first, "2026-07-10")
    assert [p.symbol for p in fresh] == ["EQ0"]

    state = store.load()
    again = propose_rebalance(config, state, scores, universe,
                              as_of="2026-07-11")
    assert new_proposals(store, state, again, "2026-07-11") == [], \
        "a standing condition proposes ONCE"

    # The condition lapses (score falls), then re-fires: proposes again.
    state = store.load()
    lapsed = propose_rebalance(config, state, {"EQ0": 40.0}, universe,
                               as_of="2026-07-12")
    new_proposals(store, state, lapsed, "2026-07-12")
    state = store.load()
    refired = propose_rebalance(config, state, scores, universe,
                                as_of="2026-07-13")
    assert [p.symbol for p in new_proposals(store, state, refired,
                                            "2026-07-13")] == ["EQ0"]
