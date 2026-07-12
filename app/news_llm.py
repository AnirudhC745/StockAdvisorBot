"""Optional local-LLM (Ollama) backend for the news engine.

Sends each article, plus a condensed form of the equity-news rubric, to a
locally-running Ollama model and parses a structured reading back. It produces
the exact same NewsSignal shape as the rule-based engine, and the final
BUY/SELL/HOLD decision runs through the same _gate(), so the two backends
honor identical user thresholds.

Everything is best-effort: if Ollama isn't running, the model isn't pulled,
the request times out, or the JSON is malformed, it transparently falls back
to the deterministic rule-based reading for that article. The app never breaks
just because the LLM is unavailable.
"""

import json
import logging
import urllib.error
import urllib.request

from app.news_data import Article
from app.news_engine import (
    NewsSignal,
    _extract_numeric,
    _gate,
    _merge_duplicates,
    _SURPRISE_WEIGHT,
    _source_tier,
    analyze_article as _rule_based_article,
)

log = logging.getLogger(__name__)

_TIMEOUT = 60  # a 12B model can take a few seconds per article

_SYSTEM_PROMPT = """You are a quantitative equity news analysis engine. Your job \
is NOT to summarize news, but to decide whether an article creates a BUY, SELL, \
or HOLD signal for the given stock.

Follow this rubric:
- Classify the event (Earnings, M&A, Analyst, Executive, Product, \
Legal/Regulatory, Contracts, Macro, Insider, Bankruptcy/Liquidity, \
Cybersecurity, SupplyChain, Dividend/Buyback, or General/Other).
- Estimate fundamental_impact from -10 (max bearish) to +10 (max bullish). Only \
strong, material changes to the company's outlook deserve large magnitudes.
- Judge market surprise: unexpected news matters far more than expected news.
- Penalize hype: buzzwords (AI, blockchain, innovation, strategic, \
next-generation) are NOT bullish without measurable evidence (revenue, contract \
value, guidance, margins).
- Reward quantitative evidence and credible sources (Reuters/Bloomberg/AP/SEC = \
high; blogs/social = low).
- importance and confidence are integers 0-100. Be conservative: most news is \
HOLD.

Respond with ONLY a JSON object, no prose, with exactly these keys:
{"signal": "BUY|SELL|HOLD", "event_type": string, "fundamental_impact": number, \
"surprise": "Completely expected|Mostly expected|Somewhat surprising|Very \
surprising|Unexpected", "time_horizon": "Intraday|1-3 days|1-4 weeks|1-6 \
months|1+ years", "importance": integer, "confidence": integer, "reasoning": \
string}"""


def _post(url: str, payload: dict, timeout: int):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def is_available(base_url: str, model: str) -> bool:
    """True only if the Ollama server is up AND the model is pulled."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        names = {m.get("name", "") for m in tags.get("models", [])}
        # Match with or without an explicit :tag (e.g. "gemma4:12b" vs "gemma4").
        return any(n == model or n.split(":")[0] == model.split(":")[0] for n in names)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


def analyze_article_llm(article: Article, settings: dict) -> NewsSignal:
    """Score one article via Ollama; fall back to rule-based on any failure."""
    base_url = settings.get("news_llm_url", "http://localhost:11434").rstrip("/")
    model = settings.get("news_llm_model", "gemma4:12b")

    user_msg = (
        f"Ticker: {article.symbol}\n"
        f"Source: {article.source}\n"
        f"Headline: {article.headline}\n"
        f"Summary: {article.summary or '(no summary)'}"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1},
    }

    try:
        resp = _post(f"{base_url}/api/chat", payload, _TIMEOUT)
        content = resp.get("message", {}).get("content", "")
        data = json.loads(content)
        return _to_signal(article, data, settings)
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        log.exception("LLM analysis failed for %s; falling back to rule-based", article.symbol)
        sig = _rule_based_article(article, settings)
        sig.backend = "rule_based (llm fallback)"
        return sig


def _to_signal(article: Article, data: dict, settings: dict) -> NewsSignal:
    """Convert the model's JSON into a NewsSignal, re-gating via shared rules."""
    fundamental = float(data.get("fundamental_impact", 0) or 0)
    fundamental = max(-10.0, min(10.0, fundamental))
    importance = int(round(float(data.get("importance", 0) or 0)))
    importance = max(0, min(100, importance))
    confidence = int(round(float(data.get("confidence", 0) or 0)))
    confidence = max(0, min(100, confidence))

    surprise = data.get("surprise", "Somewhat surprising")
    if surprise not in _SURPRISE_WEIGHT:
        surprise = "Somewhat surprising"
    surprise_w = _SURPRISE_WEIGHT[surprise]

    # Final signal runs through the same gate as rule-based so user thresholds
    # apply uniformly, regardless of what the model itself labeled it.
    signal = _gate(fundamental, importance, confidence, surprise_w, settings)

    tier, _ = _source_tier(article.source)
    numeric = _extract_numeric(f"{article.headline} {article.summary}")

    return NewsSignal(
        symbol=article.symbol,
        signal=signal,
        event_type=str(data.get("event_type", "General/Other"))[:40],
        fundamental_impact=round(fundamental, 1),
        surprise=surprise,
        time_horizon=str(data.get("time_horizon", "1-4 weeks")),
        importance=importance,
        confidence=confidence,
        source_tier=tier,
        numeric_evidence=numeric,
        reasoning=str(data.get("reasoning", "")).strip()[:500],
        headline=article.headline,
        url=article.url,
        source=article.source,
        published=article.published,
        article_ids=[article.id],
        backend="local_llm",
    )


def analyze_articles_llm(articles: list[Article], settings: dict) -> list[NewsSignal]:
    """LLM-score every article, then reuse the rule engine's dedupe + gating."""
    scored = [analyze_article_llm(a, settings) for a in articles]
    merged = _merge_duplicates(scored)
    for s in merged:
        if len(s.article_ids) > 1:
            surprise_w = _SURPRISE_WEIGHT.get(s.surprise, 0.5)
            s.signal = _gate(s.fundamental_impact, s.importance, s.confidence,
                             surprise_w, settings)
    merged.sort(key=lambda s: s.importance, reverse=True)
    return merged
