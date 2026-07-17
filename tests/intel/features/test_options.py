"""Milestone 11 gates (options): chain-read oracles, the illiquid-chain NaN
rule, contextual-only scoring stance, coverage semantics, the shared fetcher."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.clock import FrozenClock
from app.intel.core.types import Capability, Pillar
from app.intel.data.cache import TTLCache
from app.intel.data.providers.budget import RateBudget
from app.intel.features.base import SweepContext
from app.intel.features.options import (
    MIN_VALID_STRIKES,
    SPECS,
    OptionsEngine,
    fetch_options_payload,
    options_features,
)
from app.intel.features.registry import engine_registry

AS_OF = pd.Timestamp("2026-07-10")
SPOT = 100.0


def bars_stub(symbols, close=SPOT):
    idx = pd.date_range("2026-07-01", periods=5, freq="B")
    frame = pd.DataFrame({"Open": close, "High": close, "Low": close,
                          "Close": close, "Volume": 1.0}, index=idx)
    return {s: frame for s in symbols}


def side(strikes_iv_oi):
    return [{"strike": k, "iv": iv, "oi": oi, "bid": 1.0, "ask": 1.2,
             "volume": 5} for k, iv, oi in strikes_iv_oi]


def chain(calls, puts):
    return {"expiry": "2026-07-24", "days_to_expiry": 14.0,
            "calls": calls, "puts": puts}


LIQUID = chain(
    calls=side([(95, 0.32, 100), (100, 0.30, 200), (105, 0.28, 300),
                (110, 0.27, 100)]),
    puts=side([(105, 0.33, 100), (100, 0.31, 100), (95, 0.36, 500),
               (90, 0.40, 100)]),
)


# ---- feature oracles ---------------------------------------------------------------

def test_liquid_chain_oracle():
    m = options_features(LIQUID, spot=SPOT)
    assert m["opt_total_oi"] == pytest.approx(1500.0)             # 700 calls + 800 puts
    assert m["opt_put_oi_share"] == pytest.approx(800.0 / 1500.0)
    # ATM = strike nearest 100 on each side: call 0.30, put 0.31.
    assert m["opt_atm_iv"] == pytest.approx(0.305)
    # 5% OTM: put strike nearest 95 (iv .36) minus call nearest 105 (iv .28).
    assert m["opt_iv_skew"] == pytest.approx(0.36 - 0.28)


def test_illiquid_chain_is_all_nan():
    thin = chain(calls=side([(100, 0.3, 10)]),                    # 1 strike < MIN
                 puts=LIQUID["puts"])
    m = options_features(thin, spot=SPOT)
    assert all(math.isnan(v) for v in m.values()), \
        f"< {MIN_VALID_STRIKES} valid strikes per side must NaN everything"


def test_junk_rows_are_filtered_not_trusted():
    junk = chain(
        calls=side([(100, 0.001, 100), (105, 9.0, 100),           # IV out of band
                    (110, 0.3, 0), (115, 0.3, -5)]),              # dead/impossible OI
        puts=LIQUID["puts"])
    m = options_features(junk, spot=SPOT)
    assert all(math.isnan(v) for v in m.values()), "junk-only side = illiquid"


def test_bad_spot_still_reads_oi_but_not_iv_geometry():
    m = options_features(LIQUID, spot=math.nan)
    assert m["opt_total_oi"] == pytest.approx(1500.0)
    assert m["opt_put_oi_share"] == pytest.approx(800.0 / 1500.0)
    assert math.isnan(m["opt_atm_iv"]) and math.isnan(m["opt_iv_skew"])


def test_everything_is_contextual_never_scored():
    assert all(s.higher_is_better is None for s in SPECS), \
        "chain reads are context, not monotonic quality — never scored"


# ---- engine contract ---------------------------------------------------------------

def test_engine_contract_and_coverage():
    engine = engine_registry.get("options")
    assert engine.pillar == Pillar.OPTIONS
    assert engine.requires() == Capability.OPTIONS_CHAIN

    ctx = SweepContext(as_of=AS_OF, options={"A": LIQUID})
    out = engine.compute(ctx, bars_stub(["A", "B"]))
    assert list(out.df.index) == ["A"], "uncovered symbol must be ABSENT"
    assert list(out.df.columns) == [s.key for s in SPECS]
    assert all(dtype == np.float32 for dtype in out.df.dtypes)
    assert out.df.loc["A", "opt_total_oi"] == pytest.approx(1500.0)


def test_no_payload_is_empty_frame():
    engine = OptionsEngine()
    assert engine.compute(SweepContext(as_of=AS_OF), bars_stub(["A"])).df.empty


# ---- fetcher (shared read-through path) ---------------------------------------------

class CountingProvider:
    def __init__(self):
        self.calls = 0

    def fetch_options_chain(self, symbol):
        self.calls += 1
        return LIQUID


def test_fetcher_ttl_is_twelve_hours():
    clock = FrozenClock("2026-07-10T09:00:00+00:00")
    cache = TTLCache(clock=clock)
    provider = CountingProvider()

    fetch_options_payload(["A"], provider, cache=cache)
    fetch_options_payload(["A"], provider, cache=cache)
    assert provider.calls == 1, "same-half-day refetch must hit the cache"

    clock.advance(13 * 3600)                       # chains go stale twice a day
    fetch_options_payload(["A"], provider, cache=cache)
    assert provider.calls == 2


def test_fetcher_budget_tail_returned():
    clock = FrozenClock("2026-07-10T09:00:00+00:00")
    budget = RateBudget(calls_per_minute=60, burst=1, clock=clock)
    payload, unfetched = fetch_options_payload(
        ["A", "B", "C"], CountingProvider(), budget=budget)
    assert list(payload) == ["A"] and unfetched == ["B", "C"]
