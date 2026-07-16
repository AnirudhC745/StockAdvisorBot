"""CompositeScorer — config-weighted, exactly-additive, honestly-renormalized.

Scoring math (all in z-space so the tree is additive by construction):

  feature_z  = directed(winsorized cross-sectional z)     [normalize.py]
  pillar_z   = mean of the symbol's AVAILABLE feature_z within the pillar
  composite  = Σ_p  w_p_eff × pillar_z_p
  total      = 50 + 15 × composite            (clip to [0,100] display-only)

where w_p_eff renormalizes the configured pillar weights over the pillars
the SYMBOL actually has data for — and the card says which were skipped, so
a symbol scored without fundamentals is never silently comparable to one
scored with them (ARCHITECTURE.md §10).

Features whose spec has higher_is_better=None are contextual (levels,
categorical encodings): they inform the UI and the future ML model but
never contribute points.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.intel.core.config import IntelConfig
from app.intel.features.base import FeatureSpec
from app.intel.scoring import normalize
from app.intel.scoring.explain import CENTER, SCALE, Contribution, ScoreCard


class CompositeScorer:
    def __init__(self, config: IntelConfig, specs_by_key: dict[str, FeatureSpec]):
        self._config = config
        self._specs = specs_by_key
        self._weights = {k: v for k, v in config.scoring.weights().items() if v > 0}

    # ---- public ---------------------------------------------------------------

    def score(self, features: pd.DataFrame, as_of: pd.Timestamp) -> list[ScoreCard]:
        """features: wide frame, index=symbol, columns=feature keys (any
        subset of the registry's specs). Returns one card per symbol."""
        if features.empty:
            return []

        directed = self._directed_z(features)
        by_pillar = self._pillar_columns(directed.columns)

        cards: list[ScoreCard] = []
        for symbol in features.index:
            cards.append(self._score_symbol(symbol, features, directed,
                                            by_pillar, as_of))
        return cards

    # ---- internals --------------------------------------------------------------

    def _directed_z(self, features: pd.DataFrame) -> pd.DataFrame:
        lo = self._config.scoring.winsor_quantile
        hi = 1.0 - lo
        out = {}
        for key in features.columns:
            spec = self._specs.get(key)
            if spec is None or spec.higher_is_better is None:
                continue
            out[key] = normalize.directed(
                normalize.zscore(features[key], lo, hi), spec.higher_is_better)
        return pd.DataFrame(out, index=features.index)

    def _pillar_columns(self, columns) -> dict[str, list[str]]:
        by_pillar: dict[str, list[str]] = {}
        for key in columns:
            pillar = str(self._specs[key].pillar)
            if pillar in self._weights:
                by_pillar.setdefault(pillar, []).append(key)
        return by_pillar

    def _score_symbol(self, symbol, features, directed, by_pillar, as_of) -> ScoreCard:
        available: dict[str, tuple[list[str], pd.Series]] = {}
        for pillar, keys in by_pillar.items():
            row = directed.loc[symbol, keys]
            live = row.dropna()
            if not live.empty:
                available[pillar] = (list(live.index), live)

        skipped = tuple(sorted(set(by_pillar) - set(available)))
        weight_sum = sum(self._weights[p] for p in available)
        pillars: list[Contribution] = []
        composite_z = 0.0

        for pillar, (keys, live) in sorted(available.items()):
            eff_weight = self._weights[pillar] / weight_sum
            per_feature_weight = eff_weight / len(live)
            children = tuple(
                Contribution(
                    name=key,
                    weight=per_feature_weight,
                    points=float(live[key]) * per_feature_weight * SCALE,
                    raw=_finite_or_none(features.loc[symbol, key]),
                    normalized=float(live[key]),
                )
                for key in keys if key in live.index)
            pillar_points = sum(c.points for c in children)
            pillars.append(Contribution(name=pillar, weight=eff_weight,
                                        points=pillar_points, children=children))
            composite_z += float(live.mean()) * eff_weight

        total_unclipped = CENTER + SCALE * composite_z if available else math.nan
        total = (float(np.clip(total_unclipped, 0.0, 100.0))
                 if available else math.nan)
        return ScoreCard(symbol=symbol, as_of=as_of, total=total,
                         total_unclipped=(total_unclipped if available else math.nan),
                         pillars=tuple(pillars), skipped_pillars=skipped)


def _finite_or_none(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None
