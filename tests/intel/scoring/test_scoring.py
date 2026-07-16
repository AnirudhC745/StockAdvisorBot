"""Milestone 8 scoring gates: normalization semantics, EXACT contribution
additivity (property-tested on random frames), missing-pillar
renormalization, and direction handling."""

import math

import numpy as np
import pandas as pd
import pytest

from app.intel.core.config import IntelConfig, load_config
import app.intel.features.builtin  # noqa: F401 — populate the engine registry
from app.intel.features.registry import all_specs
from app.intel.scoring import normalize
from app.intel.scoring.composite import CompositeScorer
from app.intel.scoring.explain import CENTER


@pytest.fixture(scope="module")
def config() -> IntelConfig:
    return load_config(path=None)


@pytest.fixture(scope="module")
def specs():
    return all_specs()


# ---- normalize --------------------------------------------------------------------

def test_winsorize_caps_tails():
    rng = np.random.default_rng(9)
    series = pd.Series(np.concatenate([rng.normal(0, 1, 98), [1000.0, -1000.0]]))
    clipped = normalize.winsorize(series)
    assert clipped.max() < 10.0 and clipped.min() > -10.0     # tails tamed
    interior = series[(series > -2) & (series < 2)]
    assert (clipped.loc[interior.index] == interior).all()    # interior untouched


def test_zscore_properties():
    rng = np.random.default_rng(0)
    series = pd.Series(rng.normal(10, 3, 500))
    z = normalize.zscore(series)
    assert abs(z.mean()) < 0.05
    assert 0.9 < z.std() < 1.1


def test_zscore_nan_preserved_and_excluded():
    series = pd.Series([1.0, 2.0, 3.0, np.nan, 4.0])
    z = normalize.zscore(series)
    assert math.isnan(z.iloc[3])
    assert z.notna().sum() == 4


def test_zscore_degenerate_columns_are_neutral():
    constant = pd.Series([5.0] * 50)
    assert (normalize.zscore(constant) == 0.0).all()
    tiny = pd.Series([1.0, np.nan, np.nan])
    z = normalize.zscore(tiny)
    assert z.iloc[0] == 0.0 and math.isnan(z.iloc[1])


def test_directed_flips_and_drops():
    series = pd.Series([1.0, -1.0])
    assert (normalize.directed(series, True) == series).all()
    assert (normalize.directed(series, False) == -series).all()
    assert normalize.directed(series, None).isna().all()


# ---- composite: additivity is EXACT -------------------------------------------------

def _fake_universe(specs, n=120, seed=0, columns=None):
    """Random feature frame over real registry specs (only directional ones
    are scoreable; NaNs injected to exercise coverage paths)."""
    rng = np.random.default_rng(seed)
    keys = columns or [k for k, s in specs.items() if s.higher_is_better is not None]
    idx = pd.Index([f"S{i:03d}" for i in range(n)], name="symbol")
    df = pd.DataFrame(rng.normal(0, 1, (n, len(keys))), index=idx, columns=keys)
    mask = rng.random(df.shape) < 0.07                # 7% missing
    return df.mask(mask)


def test_contributions_sum_exactly(config, specs):
    frame = _fake_universe(specs, n=150, seed=1)
    cards = CompositeScorer(config, specs).score(frame, pd.Timestamp("2026-07-10"))
    assert len(cards) == 150
    for card in cards:
        for pillar in card.pillars:
            child_sum = sum(c.points for c in pillar.children)
            assert pillar.points == pytest.approx(child_sum, abs=1e-9)
        pillar_sum = sum(p.points for p in card.pillars)
        assert card.total_unclipped - CENTER == pytest.approx(pillar_sum, abs=1e-6)


def test_missing_pillar_renormalizes_and_stamps(config, specs):
    frame = _fake_universe(specs, n=50, seed=2)
    pattern_cols = [k for k in frame.columns if specs[k].pillar == "patterns"]
    frame.loc["S000", pattern_cols] = np.nan          # one symbol loses a pillar

    cards = {c.symbol: c
             for c in CompositeScorer(config, specs).score(
                 frame, pd.Timestamp("2026-07-10"))}
    poor = cards["S000"]
    rich = cards["S001"]
    assert "patterns" in poor.skipped_pillars
    assert not rich.skipped_pillars
    assert sum(p.weight for p in poor.pillars) == pytest.approx(1.0)
    assert sum(p.weight for p in rich.pillars) == pytest.approx(1.0)


def test_all_nan_symbol_gets_nan_total(config, specs):
    frame = _fake_universe(specs, n=10, seed=3)
    frame.loc["S000"] = np.nan
    cards = {c.symbol: c
             for c in CompositeScorer(config, specs).score(
                 frame, pd.Timestamp("2026-07-10"))}
    assert math.isnan(cards["S000"].total)
    assert cards["S000"].skipped_pillars              # everything skipped


def test_contextual_features_never_score(config, specs):
    contextual = [k for k, s in specs.items() if s.higher_is_better is None][:3]
    directional = [k for k, s in specs.items() if s.higher_is_better is not None][:3]
    frame = _fake_universe(specs, n=30, seed=4, columns=contextual + directional)
    cards = CompositeScorer(config, specs).score(frame, pd.Timestamp("2026-07-10"))
    scored_names = {c.name for card in cards for p in card.pillars
                    for c in p.children}
    assert scored_names.isdisjoint(contextual)
    assert scored_names & set(directional)


def test_direction_actually_inverts(config, specs):
    """A feature marked lower-is-better must reward the LOW symbol."""
    key = next(k for k, s in specs.items() if s.higher_is_better is False)
    idx = pd.Index([f"S{i}" for i in range(10)], name="symbol")
    frame = pd.DataFrame({key: np.linspace(0, 9, 10)}, index=idx)
    cards = CompositeScorer(config, specs).score(frame, pd.Timestamp("2026-07-10"))
    by_symbol = {c.symbol: c.total_unclipped for c in cards}
    assert by_symbol["S0"] > by_symbol["S9"]


def test_explain_renders(config, specs):
    frame = _fake_universe(specs, n=20, seed=5)
    card = CompositeScorer(config, specs).score(frame, pd.Timestamp("2026-07-10"))[0]
    text = card.explain()
    assert card.symbol in text and "weight" in text
    assert card.top_drivers()                          # non-empty one-liner
    row = card.to_row()
    assert row["intel_score"] == card.total
    assert any(k.startswith("pts_") for k in row)
