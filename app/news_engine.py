"""Deterministic, rule-based news-signal engine.

Codifies the 10-step equity-news rubric into pure Python so it runs offline
with no LLM and no per-article cost:

  1. classify the event type          6. extract numeric evidence
  2. estimate fundamental impact      7. score importance 0-100 (weighted)
  3. gauge market surprise            8. gate BUY / SELL / HOLD
  4. estimate time horizon            9. merge duplicate coverage
  5. penalize hype without substance  10. weight source credibility

The engine never "reads" prose the way an LLM would -- it matches the rubric's
own keyword lists, source tiers, and numeric patterns. The optional local-LLM
backend (app.news_llm) produces the same NewsSignal shape for callers that
want deeper reading.
"""

import datetime
import re
from dataclasses import dataclass, field

from app.news_data import Article

# --- Step 10: source credibility tiers -> confidence weight ------------------
_SOURCE_TIERS = [
    (1, 1.00, ["reuters", "bloomberg", "associated press", " ap ", "sec.gov",
               "sec filing", "press release", "businesswire", "business wire",
               "globenewswire", "globe newswire", "prnewswire", "pr newswire",
               "earnings call", "8-k", "10-q", "10-k"]),
    (2, 0.80, ["cnbc", "wall street journal", "wsj", "financial times",
               "barron", "the information"]),
    (3, 0.60, ["yahoo", "seeking alpha", "seekingalpha", "marketwatch",
               "motley fool", "fool.com", "investing.com", "benzinga",
               "zacks", "thestreet"]),
]
_TIER4_WEIGHT = 0.35  # blogs / unknown / social


def _source_tier(source: str) -> tuple[int, float]:
    s = f" {source.lower()} "
    for tier, weight, names in _SOURCE_TIERS:
        if any(name in s for name in names):
            return tier, weight
    return 4, _TIER4_WEIGHT


# --- Step 1: event taxonomy --------------------------------------------------
# Each event type carries a base `magnitude` (0-10, how market-moving the
# category is at all) plus phrase lists that establish direction. Detection is
# by phrase presence in headline+summary; the category with the most weighted
# hits wins, and direction = sign(bullish_hits - bearish_hits).
@dataclass
class _EventType:
    name: str
    magnitude: float
    horizon: str
    bullish: list[str] = field(default_factory=list)
    bearish: list[str] = field(default_factory=list)
    neutral: list[str] = field(default_factory=list)


_EVENTS = [
    _EventType(
        "Earnings", 9.0, "1-6 months",
        bullish=["earnings beat", "beat estimates", "beats estimates", "tops estimates",
                 "topped estimates", "beat expectations", "beats expectations",
                 "revenue beat", "profit beat", "better than expected", "record revenue",
                 "record profit", "record earnings", "raised guidance", "raises guidance",
                 "guidance raise", "boosts outlook", "raised outlook", "upbeat forecast",
                 "strong results", "blowout quarter"],
        bearish=["earnings miss", "missed estimates", "misses estimates", "revenue miss",
                 "profit miss", "worse than expected", "cut guidance", "cuts guidance",
                 "guidance cut", "lowered guidance", "lowers guidance", "slashes outlook",
                 "profit warning", "warns on", "disappointing results", "weak results",
                 "misses expectations"]),
    _EventType(
        "M&A", 9.0, "1-6 months",
        bullish=["to acquire", "acquisition of", "acquires", "to be acquired",
                 "agrees to buy", "takeover bid", "buyout offer", "to merge with",
                 "merger agreement", "deal to buy", "agreed to acquire", "acquired by"],
        neutral=["merger", "takeover", "buyout", "in talks to"]),
    _EventType(
        "Legal/Regulatory", 9.0, "1-6 months",
        bullish=["fda approval", "fda approves", "fda cleared", "receives approval",
                 "wins approval", "granted approval", "lawsuit dismissed",
                 "cleared by regulators", "settlement reached", "wins case", "court rules in"],
        bearish=["doj investigation", "sec lawsuit", "sec charges", "sec investigation",
                 "antitrust", "lawsuit", "class action", "probe", "subpoena", "fined",
                 "penalty", "fda rejection", "fda rejects", "complete response letter",
                 "recall", "tariff", "tariffs", "sanction", "injunction", "indicted"]),
    _EventType(
        "Bankruptcy/Liquidity", 10.0, "1+ years",
        bearish=["bankruptcy", "chapter 11", "chapter 7", "debt default", "defaults on",
                 "going concern", "liquidity crisis", "insolvency", "insolvent",
                 "restructuring", "debt restructuring", "files for bankruptcy",
                 "delisting", "delisted"]),
    _EventType(
        "Cybersecurity", 7.0, "1-4 weeks",
        bearish=["data breach", "ransomware", "security incident", "hacked", "cyberattack",
                 "cyber attack", "breach exposed", "data leak", "compromised", "hackers"]),
    _EventType(
        "SupplyChain", 6.0, "1-4 weeks",
        bullish=["capacity expansion", "ramps production", "expands production",
                 "boosts output"],
        bearish=["factory shutdown", "plant shutdown", "shortage", "shortages",
                 "export restriction", "export restrictions", "supply disruption",
                 "production halt", "halts production", "supply constraints"]),
    _EventType(
        "Analyst", 5.0, "1-4 weeks",
        bullish=["upgrade", "upgraded", "upgrades", "price target raised",
                 "raises price target", "raised price target", "hikes price target",
                 "initiated at buy", "outperform", "overweight", "buy rating",
                 "top pick", "reiterates buy"],
        bearish=["downgrade", "downgraded", "downgrades", "price target cut",
                 "cuts price target", "lowers price target", "lowered price target",
                 "underperform", "underweight", "sell rating", "initiated at sell"]),
    _EventType(
        "Executive", 5.0, "1-4 weeks",
        bullish=["appoints new ceo", "names new ceo", "new ceo", "hires ceo"],
        bearish=["ceo resignation", "ceo resigns", "ceo steps down", "cfo resignation",
                 "cfo resigns", "cfo steps down", "executive departs", "abrupt departure",
                 "steps down", "ousted", "fired"]),
    _EventType(
        "Product", 6.0, "1-4 weeks",
        bullish=["new chip", "drug approval", "product launch", "launches", "unveils",
                 "new product", "major partnership", "partnership with", "rolls out",
                 "breakthrough", "positive trial", "phase 3 success", "wins contract"]),
    _EventType(
        "Contracts", 6.0, "1-4 weeks",
        bullish=["government contract", "defense contract", "awarded contract",
                 "awarded a contract", "secures contract", "wins deal", "new contract",
                 "enterprise customer", "multi-year deal", "signs deal", "landmark deal",
                 "wins $", "deal to order", "order worth"]),
    _EventType(
        "Insider", 5.0, "1-4 weeks",
        bullish=["insider buying", "insider purchase", "ceo buys", "director buys",
                 "insiders buy", "bought shares"],
        bearish=["insider selling", "insider sells", "insiders sell", "dumps shares",
                 "sold shares", "unloads shares"]),
    _EventType(
        "Dividend/Buyback", 6.0, "1-6 months",
        bullish=["dividend increase", "raises dividend", "hikes dividend", "boosts dividend",
                 "special dividend", "stock buyback", "share buyback", "share repurchase",
                 "repurchase program", "buyback program"],
        bearish=["dividend cut", "cuts dividend", "suspends dividend", "slashes dividend",
                 "eliminates dividend", "halts dividend"]),
    _EventType(
        "Macro", 3.0, "1-6 months",
        neutral=["inflation", "interest rates", "cpi", "ppi", "unemployment", "fomc",
                 "federal reserve", "the fed", "rate hike", "rate cut", "jobs report"]),
]

# --- Step 5: hype buzzwords (bullish only when backed by numbers) ------------
_HYPE_WORDS = ["ai ", "a.i.", "metaverse", "blockchain", "crypto", "web3",
               "innovation", "innovative", "strategic", "next generation",
               "next-gen", "revolutionary", "disruptive", "synergy", "synergies",
               "visionary", "cutting edge", "cutting-edge", "game-changer",
               "game changer", "paradigm", "transformational"]

# --- Step 3: surprise cues ---------------------------------------------------
_SURPRISE_STRONG = ["unexpected", "unexpectedly", "surprise", "surprising", "shock",
                    "shocking", "abruptly", "sudden", "unforeseen", "stuns", "stunning",
                    "out of nowhere", "shockingly"]
_SURPRISE_MILD = ["better than expected", "worse than expected", "beat", "miss",
                  "tops", "misses", "unusual"]
_EXPECTED_CUES = ["as expected", "in line with", "in-line", "matches estimates",
                  "as anticipated", "widely expected", "rumored", "reported earlier",
                  "confirms prior", "reaffirms", "long-awaited", "months of rumors"]

# --- Step 6: numeric evidence patterns ---------------------------------------
_PCT_RE = re.compile(r"[-+]?\d{1,3}(?:\.\d+)?\s?%")
_MONEY_RE = re.compile(
    r"\$\s?\d[\d,]*(?:\.\d+)?\s?(?:trillion|billion|million|thousand|[tbmk])?\b",
    re.IGNORECASE,
)
_NUM_KEYWORD_RE = re.compile(
    r"\b(?:eps|revenue|guidance|contract|deal|order|backlog|margin|shares?|units?|"
    r"subscribers?|users?|customers?|cash flow|free cash flow|debt)\b",
    re.IGNORECASE,
)

_SURPRISE_WEIGHT = {
    "Completely expected": 0.10,
    "Mostly expected": 0.30,
    "Somewhat surprising": 0.50,
    "Very surprising": 0.80,
    "Unexpected": 1.00,
}


@dataclass
class NewsSignal:
    symbol: str
    signal: str  # "BUY" | "SELL" | "HOLD"
    event_type: str
    fundamental_impact: float  # -10..+10
    surprise: str
    time_horizon: str
    importance: int  # 0..100
    confidence: int  # 0..100
    source_tier: int
    numeric_evidence: list[str]
    reasoning: str
    headline: str
    url: str
    source: str
    published: datetime.datetime
    article_ids: list[str] = field(default_factory=list)
    backend: str = "rule_based"

    def dedupe_key(self) -> str:
        """Stable key for 'already notified about this event' tracking."""
        return f"{self.symbol}:{self.event_type}:{self.signal}:{self.headline[:60].lower()}"

    def to_record(self) -> dict:
        """JSON-serializable form persisted in state['news_history']."""
        return {
            "timestamp": self.published.isoformat(),
            "symbol": self.symbol,
            "signal": self.signal,
            "event_type": self.event_type,
            "importance": self.importance,
            "confidence": self.confidence,
            "fundamental_impact": self.fundamental_impact,
            "time_horizon": self.time_horizon,
            "surprise": self.surprise,
            "headline": self.headline,
            "url": self.url,
            "source": self.source,
            "reasoning": self.reasoning,
            "backend": self.backend,
        }


def _classify(text: str) -> tuple[_EventType | None, int, int]:
    """Return (best event type, bullish_hits, bearish_hits) for the article."""
    best = None
    best_score = 0
    best_bull = best_bear = 0
    for ev in _EVENTS:
        bull = sum(1 for p in ev.bullish if p in text)
        bear = sum(1 for p in ev.bearish if p in text)
        neu = sum(1 for p in ev.neutral if p in text)
        hits = bull + bear + neu
        if hits == 0:
            continue
        # Weight by category magnitude so a big-deal category outranks a minor
        # one on an equal hit count.
        score = hits * ev.magnitude
        if score > best_score:
            best, best_score, best_bull, best_bear = ev, score, bull, bear
    return best, best_bull, best_bear


def _extract_numeric(raw_text: str) -> list[str]:
    found = []
    found += _PCT_RE.findall(raw_text)
    found += [m.group(0).strip() for m in _MONEY_RE.finditer(raw_text)]
    # De-dup while preserving order, cap for display sanity.
    seen = set()
    out = []
    for f in found:
        k = f.lower().replace(" ", "")
        if k not in seen:
            seen.add(k)
            out.append(f.strip())
    return out[:8]


def _surprise_category(text: str) -> str:
    if any(c in text for c in _EXPECTED_CUES):
        # An "expected" cue downgrades even if a mild beat/miss word is present.
        return "Mostly expected"
    if any(c in text for c in _SURPRISE_STRONG):
        return "Very surprising"
    if any(c in text for c in _SURPRISE_MILD):
        return "Somewhat surprising"
    # Default: news that got written up is at least somewhat notable. Only an
    # explicit "expected/telegraphed" cue pulls it below the surprising bar.
    return "Somewhat surprising"


def analyze_article(article: Article, settings: dict) -> NewsSignal:
    """Score a single article through the full rubric into a NewsSignal."""
    text = article.text  # lowercased headline+summary
    raw = f"{article.headline} {article.summary}"

    ev, bull, bear = _classify(text)
    tier, tier_weight = _source_tier(article.source)
    numeric = _extract_numeric(raw)
    has_numbers = bool(numeric) or bool(_NUM_KEYWORD_RE.search(raw))

    # --- Step 5: hype without substance ---
    hype_hits = sum(1 for w in _HYPE_WORDS if w in text)
    hype_penalty = 0.0
    if hype_hits and not has_numbers:
        hype_penalty = min(2.0, 0.7 * hype_hits)

    if ev is None:
        # No recognized catalyst -- neutral, low importance.
        return NewsSignal(
            symbol=article.symbol, signal="HOLD", event_type="General/Other",
            fundamental_impact=0.0, surprise="Mostly expected",
            time_horizon="1-4 weeks", importance=max(0, int(round(tier_weight * 12))),
            confidence=int(round(tier_weight * 30)), source_tier=tier,
            numeric_evidence=numeric,
            reasoning="No recognized market-moving catalyst detected in the "
                      "headline or summary; treated as background coverage.",
            headline=article.headline, url=article.url, source=article.source,
            published=article.published, article_ids=[article.id],
        )

    # --- Step 1/2: direction + fundamental impact (-10..+10) ---
    if bull > bear:
        direction = 1
    elif bear > bull:
        direction = -1
    else:
        # Category matched only on neutral cues (e.g. bare "merger", macro) --
        # M&A leans bullish for the named company; macro/other stays neutral.
        direction = 1 if ev.name == "M&A" else 0

    surprise = _surprise_category(text)
    surprise_w = _SURPRISE_WEIGHT[surprise]

    base_impact = direction * ev.magnitude * 0.8
    # Numeric evidence sharpens conviction in the established direction.
    evidence_boost = direction * min(2.0, 0.5 * len(numeric))
    fundamental = base_impact + evidence_boost - direction * hype_penalty
    fundamental = max(-10.0, min(10.0, fundamental))

    # --- Step 7: importance (0-100), weighted per the rubric ---
    importance = (
        (abs(fundamental) / 10.0) * 35      # fundamental impact 35%
        + surprise_w * 20                    # market surprise 20%
        + tier_weight * 15                   # source credibility 15%
        + (ev.magnitude / 10.0) * 15         # magnitude of event 15%
        + min(1.0, len(numeric) / 3.0) * 10  # quantitative evidence 10%
        + _recency_weight(article.published) * 5  # recency 5%
    )
    importance = int(round(max(0, min(100, importance))))

    # Confidence: how much we trust the read. Anchored on source quality and
    # our directional conviction (|fundamental|), with surprise and hard
    # numbers as bonuses -- so a Tier-1 report of a self-evidently major event
    # (bankruptcy, FDA ruling) is confident even without figures, while a
    # vague low-tier item is not.
    confidence = 100 * (
        0.45 * tier_weight
        + 0.35 * (abs(fundamental) / 10.0)
        + 0.20 * surprise_w
    )
    confidence += min(12, 6 * len(numeric))  # hard-number corroboration bonus
    if hype_penalty:
        confidence *= 0.8
    confidence = int(round(max(0, min(100, confidence))))

    signal = _gate(fundamental, importance, confidence, surprise_w, settings)

    reasoning = _build_reasoning(
        ev, direction, fundamental, surprise, tier, numeric, hype_hits, hype_penalty
    )

    return NewsSignal(
        symbol=article.symbol, signal=signal, event_type=ev.name,
        fundamental_impact=round(fundamental, 1), surprise=surprise,
        time_horizon=ev.horizon, importance=importance, confidence=confidence,
        source_tier=tier, numeric_evidence=numeric, reasoning=reasoning,
        headline=article.headline, url=article.url, source=article.source,
        published=article.published, article_ids=[article.id],
    )


def _gate(fundamental, importance, confidence, surprise_w, settings) -> str:
    # Thresholds are inclusive minimums: an item landing exactly on a
    # configured floor (e.g. importance 70) still qualifies.
    min_imp = settings.get("news_min_importance", 70)
    min_conf = settings.get("news_min_confidence", 75)
    surprising = surprise_w >= 0.5
    if fundamental > 5 and importance >= min_imp and confidence >= min_conf and surprising:
        return "BUY"
    if fundamental < -5 and importance >= min_imp and confidence >= min_conf and surprising:
        return "SELL"
    return "HOLD"


def _recency_weight(published: datetime.datetime) -> float:
    now = datetime.datetime.now(tz=datetime.timezone.utc)
    if published.tzinfo is None:
        published = published.replace(tzinfo=datetime.timezone.utc)
    age_days = max(0.0, (now - published).total_seconds() / 86400.0)
    # 1.0 today, decaying to ~0 over a week.
    return max(0.0, 1.0 - age_days / 7.0)


def _build_reasoning(ev, direction, fundamental, surprise, tier, numeric,
                     hype_hits, hype_penalty) -> str:
    lean = {1: "bullish", -1: "bearish", 0: "neutral"}[direction]
    parts = [
        f"{ev.name} event read as {lean} (fundamental impact {fundamental:+.1f}/10).",
        f"Market surprise: {surprise.lower()}.",
        f"Source tier {tier}.",
    ]
    if numeric:
        parts.append("Quantitative evidence: " + ", ".join(numeric[:5]) + ".")
    else:
        parts.append("No hard numbers in the text.")
    if hype_penalty:
        parts.append(
            f"Penalized for {hype_hits} hype buzzword(s) without measurable "
            f"business impact."
        )
    return " ".join(parts)


# --- Step 9: duplicate coverage merge ----------------------------------------
_STOP = {"the", "a", "an", "to", "of", "in", "on", "for", "and", "as", "at",
         "by", "is", "its", "with", "after", "over", "amid", "says", "said",
         "new", "up", "down", "inc", "corp"}


def _sig_tokens(headline: str) -> set:
    # Keep 2+ char tokens (so figures like "20" in "up 20%" help match the
    # same story across differently-worded headlines) minus common stopwords.
    words = re.findall(r"[a-z0-9]+", headline.lower())
    return {w for w in words if len(w) >= 2 and w not in _STOP}


def _merge_duplicates(signals: list[NewsSignal]) -> list[NewsSignal]:
    """Collapse multiple articles covering the same event into one signal.

    Builds connected components where an edge links two signals that share
    event type + direction sign and whose headlines overlap (Jaccard >= 0.30).
    Using components (not just anchor comparison) makes merging transitive, so
    three differently-worded takes on one story collapse together even if the
    first and third barely overlap. Corroboration nudges confidence up, capped.
    """
    n = len(signals)
    tokens = [_sig_tokens(s.headline) for s in signals]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    for i in range(n):
        for j in range(i + 1, n):
            if signals[i].event_type != signals[j].event_type:
                continue
            if not _same_sign(signals[i].fundamental_impact, signals[j].fundamental_impact):
                continue
            a, b = tokens[i], tokens[j]
            if a and b and len(a & b) / len(a | b) >= 0.30:
                union(i, j)

    groups: dict[int, list[NewsSignal]] = {}
    for i, sig in enumerate(signals):
        groups.setdefault(find(i), []).append(sig)

    merged: list[NewsSignal] = []
    for group in groups.values():
        if len(group) == 1:
            merged.append(group[0])
            continue
        # Representative = highest-importance article in the cluster.
        rep = max(group, key=lambda s: s.importance)
        rep.article_ids = [aid for g in group for aid in g.article_ids]
        bump = min(10, 3 * (len(group) - 1))
        rep.confidence = min(100, rep.confidence + bump)
        rep.reasoning += f" Corroborated by {len(group)} articles (+{bump} confidence)."
        merged.append(rep)
    return merged


def _same_sign(a: float, b: float) -> bool:
    return (a >= 0) == (b >= 0)


def analyze_articles(articles: list[Article], settings: dict) -> list[NewsSignal]:
    """Full rule-based pass: score every article, then merge duplicates.

    Returned signals are sorted by importance (desc). Re-gates merged signals
    so added corroboration confidence can promote a HOLD to BUY/SELL.
    """
    scored = [analyze_article(a, settings) for a in articles]
    merged = _merge_duplicates(scored)
    for s in merged:
        if len(s.article_ids) > 1:  # merged -> confidence changed, re-gate
            surprise_w = _SURPRISE_WEIGHT.get(s.surprise, 0.5)
            s.signal = _gate(s.fundamental_impact, s.importance, s.confidence,
                             surprise_w, settings)
    merged.sort(key=lambda s: s.importance, reverse=True)
    return merged
