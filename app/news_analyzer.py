"""Backend dispatcher for news analysis.

Single entry point the UI and poller call. Picks the configured backend
(rule-based or local LLM), verifies the LLM is actually reachable before using
it, and always degrades gracefully to the rule-based engine so a scan never
silently produces nothing.
"""

import logging

from app import news_engine, news_llm
from app.news_data import Article
from app.news_engine import NewsSignal
from app.ollama_manager import ollama_manager

log = logging.getLogger(__name__)


def analyze(articles: list[Article], settings: dict) -> tuple[list[NewsSignal], str]:
    """Return (signals, backend_used). backend_used names what actually ran,
    including a fallback note when the requested LLM wasn't available."""
    backend = settings.get("news_backend", "rule_based")

    if backend == "local_llm":
        url = settings.get("news_llm_url", "http://localhost:11434")
        model = settings.get("news_llm_model", "gemma4:12b")
        if not ollama_manager.is_server_up(url):
            ollama_manager.start(url)  # best-effort; is_available() below covers failure
        if news_llm.is_available(url, model):
            cap = int(settings.get("news_llm_max_articles", 15))
            # Articles arrive newest-first; the LLM reads the freshest slice,
            # the rest are covered by the fast rule-based pass below merged in.
            subset = articles[:cap]
            llm_signals = news_llm.analyze_articles_llm(subset, settings)
            if len(articles) > cap:
                rest = news_engine.analyze_articles(articles[cap:], settings)
                llm_signals = _combine(llm_signals, rest)
            return llm_signals, f"local_llm ({model})"
        log.warning("Ollama backend requested but %s not available; using rule-based", model)
        signals = news_engine.analyze_articles(articles, settings)
        return signals, "rule_based (LLM unavailable)"

    return news_engine.analyze_articles(articles, settings), "rule_based"


def _combine(primary: list[NewsSignal], secondary: list[NewsSignal]) -> list[NewsSignal]:
    """Concatenate two already-analyzed signal lists, keeping importance order."""
    combined = primary + secondary
    combined.sort(key=lambda s: s.importance, reverse=True)
    return combined
