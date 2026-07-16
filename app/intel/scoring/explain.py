"""The explanation tree (ARCHITECTURE.md D6): every score decomposes into
named, exactly-additive parts.

Invariant (property-tested): a node's `points` equals the sum of its
children's, and the card's total equals 50 + Σ pillar points. A score you
can't decompose is a score you can't debug — this structure is the whole
reason the rules-first path exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

#: total = CENTER + SCALE x composite_z. Winsorized z's are bounded ~±2.4,
#: so totals live in roughly [14, 86]; the safety clip to [0, 100] applies
#: to the DISPLAYED total only — additivity is exact on the unclipped sum.
CENTER = 50.0
SCALE = 15.0


@dataclass(frozen=True)
class Contribution:
    """One node of the tree: a feature, or a pillar aggregating features."""

    name: str
    weight: float                    # effective weight after renormalization
    points: float                    # additive contribution to the parent
    raw: float | None = None         # feature nodes: the raw value
    normalized: float | None = None  # feature nodes: direction-adjusted z
    children: tuple["Contribution", ...] = ()


@dataclass(frozen=True)
class ScoreCard:
    symbol: str
    as_of: pd.Timestamp
    total: float                          # displayed: clipped to [0, 100]
    total_unclipped: float                # additivity holds on this one
    pillars: tuple[Contribution, ...]
    skipped_pillars: tuple[str, ...] = field(default=())

    # ---- renderings ----------------------------------------------------------

    def top_drivers(self, n_positive: int = 3, n_negative: int = 2) -> str:
        """One-line summary: the strongest named reasons, both ways."""
        features = [child for pillar in self.pillars for child in pillar.children]
        ranked = sorted(features, key=lambda c: c.points, reverse=True)
        ups = [c for c in ranked if c.points > 0][:n_positive]
        downs = [c for c in reversed(ranked) if c.points < 0][:n_negative]
        parts = [f"+{c.points:.1f} {c.name}" for c in ups]
        parts += [f"{c.points:.1f} {c.name}" for c in downs]
        return " · ".join(parts) if parts else "no scored features"

    def explain(self, depth: int = 2, max_children: int = 5) -> str:
        """Indented tree, pillars sorted by |points|, features likewise."""
        lines = [f"{self.symbol}: {self.total:.0f} "
                 f"(= {CENTER:.0f} baseline {self.total_unclipped - CENTER:+.1f})"]
        for pillar in sorted(self.pillars, key=lambda p: abs(p.points), reverse=True):
            lines.append(f"  {pillar.points:+7.2f}  {pillar.name} "
                         f"(weight {pillar.weight:.0%})")
            if depth < 2:
                continue
            children = sorted(pillar.children, key=lambda c: abs(c.points),
                              reverse=True)[:max_children]
            for child in children:
                raw = "" if child.raw is None else f"  [{child.raw:,.2f}]"
                lines.append(f"    {child.points:+7.2f}  {child.name}{raw}")
            hidden = len(pillar.children) - len(children)
            if hidden > 0:
                rest = sum(c.points for c in
                           sorted(pillar.children, key=lambda c: abs(c.points),
                                  reverse=True)[max_children:])
                lines.append(f"    {rest:+7.2f}  … {hidden} smaller features")
        if self.skipped_pillars:
            lines.append(f"  (no data: {', '.join(self.skipped_pillars)} — "
                         f"weights renormalized)")
        return "\n".join(lines)

    def to_row(self) -> dict:
        """Flat dict for persistence: total + per-pillar points."""
        row = {"intel_score": self.total,
               "intel_score_unclipped": self.total_unclipped}
        for pillar in self.pillars:
            row[f"pts_{pillar.name}"] = pillar.points
        return row
