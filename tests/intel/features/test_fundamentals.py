"""Milestone 10 gates (fundamentals): orientation-safe valuation math,
sector-relative oracles, staleness provenance, coverage semantics."""

import math
import time

import numpy as np
import pandas as pd
import pytest

from app.intel.core.types import Capability, Pillar
from app.intel.features.base import SweepContext
from app.intel.features.fundamentals import (
    MAX_PROFILE_AGE_DAYS,
    SPECS,
    FundamentalsEngine,
    fundamental_features,
    profiles_payload,
)
from app.intel.features.registry import engine_registry


def bars_stub(symbols):
    idx = pd.date_range("2026-07-01", periods=5, freq="B")
    frame = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0,
                          "Close": 1.0, "Volume": 1.0}, index=idx)
    return {s: frame for s in symbols}


PROFILE = {
    "pe": 20.0, "price_to_sales": 4.0, "free_cash_flow": 5e9,
    "market_cap": 1e11, "profit_margin_pct": 25.0, "roe_pct": 30.0,
    "debt_to_equity": 80.0, "revenue_growth_pct": 15.0,
    "earnings_growth_pct": 20.0, "inst_own_pct": 70.0,
    "short_float_pct": 2.5, "sector": "Tech",
}


# ---- per-symbol math ---------------------------------------------------------------

def test_yields_are_orientation_safe():
    m = fundamental_features(PROFILE)
    assert m["fund_earnings_yield"] == pytest.approx(0.05)     # 1/20
    assert m["fund_sales_yield"] == pytest.approx(0.25)        # 1/4
    assert m["fund_fcf_yield"] == pytest.approx(0.05)          # 5e9/1e11


def test_loss_maker_is_unrankable_not_cheap():
    m = fundamental_features({**PROFILE, "pe": -8.0})
    assert math.isnan(m["fund_earnings_yield"]), \
        "negative PE must be NaN — a loss-maker is not 'cheap'"
    m = fundamental_features({**PROFILE, "price_to_sales": 0.0})
    assert math.isnan(m["fund_sales_yield"])


def test_missing_fields_stay_nan():
    m = fundamental_features({"pe": 15.0})                      # sparse profile
    assert m["fund_earnings_yield"] == pytest.approx(1 / 15)
    assert math.isnan(m["fund_revenue_growth_pct"])
    assert math.isnan(m["fund_fcf_yield"])


# ---- staleness provenance -------------------------------------------------------------

def test_profiles_payload_staleness_gate():
    now = time.time()
    cache = {
        "FRESH": {"data": PROFILE, "fetched_at": now - 3600},
        "STALE": {"data": PROFILE,
                  "fetched_at": now - (MAX_PROFILE_AGE_DAYS + 1) * 86400},
        "FAILED": {"data": None, "fetched_at": now},
        "MISSING_TS": {"data": PROFILE},                        # fetched_at absent -> 0
    }
    payload = profiles_payload(cache, ["FRESH", "STALE", "FAILED", "MISSING_TS", "GHOST"],
                               now=now)
    assert set(payload) == {"FRESH"}, \
        "stale/failed/unknown profiles are not coverage — fossils don't score"


# ---- sector relatives ------------------------------------------------------------------

def test_sector_relative_median_cohort_and_unknown():
    payload = {
        "T1": {**PROFILE, "pe": 10.0},                          # ey 0.100
        "T2": {**PROFILE, "pe": 20.0},                          # ey 0.050
        "T3": {**PROFILE, "pe": 40.0},                          # ey 0.025
        "F1": {**PROFILE, "pe": 8.0},                           # cohort of 2
        "F2": {**PROFILE, "pe": 12.0},
        "U1": {**PROFILE, "pe": 5.0},                           # unknown sector
    }
    sectors = {"T1": "Tech", "T2": "Tech", "T3": "Tech",
               "F1": "Fin", "F2": "Fin"}
    engine = FundamentalsEngine()
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"),
                       sector_by_symbol=sectors, fundamentals=payload)
    df = engine.compute(ctx, bars_stub(payload)).df

    assert df.loc["T1", "fund_ey_vs_sector"] == pytest.approx(0.05, abs=1e-6)
    assert df.loc["T2", "fund_ey_vs_sector"] == pytest.approx(0.0, abs=1e-6)
    assert df.loc["T3", "fund_ey_vs_sector"] == pytest.approx(-0.025, abs=1e-6)
    assert math.isnan(df.loc["F1", "fund_ey_vs_sector"])        # cohort < 3
    assert math.isnan(df.loc["U1", "fund_ey_vs_sector"])        # unknown bucket


# ---- engine contract -----------------------------------------------------------------

def test_engine_contract_and_coverage():
    engine = engine_registry.get("fundamentals")
    assert engine.pillar == Pillar.FUNDAMENTALS
    assert engine.requires() == Capability.PROFILES

    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"),
                       fundamentals={"A": PROFILE})
    out = engine.compute(ctx, bars_stub(["A", "B"]))
    assert list(out.df.index) == ["A"], "uncovered symbol B must be ABSENT"
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    for spec in SPECS:
        assert spec.description.strip()


def test_no_payload_is_empty_frame():
    engine = FundamentalsEngine()
    ctx = SweepContext(as_of=pd.Timestamp("2026-07-10"))
    assert engine.compute(ctx, bars_stub(["A"])).df.empty
