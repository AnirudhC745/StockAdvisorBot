"""JSON-based persistence for portfolio, settings, and alert history.

Everything lives under ~/Library/Application Support/StockAdvisorBot so it
survives app restarts and is easy to find/back up.
"""

import json
from pathlib import Path

APP_SUPPORT_DIR = Path.home() / "Library" / "Application Support" / "StockAdvisorBot"
STATE_FILE = APP_SUPPORT_DIR / "state.json"

DEFAULT_SETTINGS = {
    "poll_interval_minutes": 5,
    "ma_short_window": 20,
    "ma_long_window": 50,
    # When True, the trend-crossover check also sweeps the whole US market
    # (via the screener's cached universe bars), not just holdings/watchlist.
    "scan_universe": False,
    # --- Intel-score alerts (platform M8) ---
    # Alert when a holdings/watchlist symbol's multi-pillar intel score
    # crosses the enter threshold for `persistence` consecutive checks
    # (hysteresis: no exit alert until it falls to the exit threshold).
    "intel_alerts_enabled": False,
    "intel_enter_score": 80.0,
    "intel_exit_score": 70.0,
    "intel_min_persistence": 2,
    "rsi_window": 14,
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "analyst_threshold_pct": 10.0,
    "market_hours_only": True,
    # --- News signal engine ---
    "news_enabled": True,
    # "rule_based" (deterministic, always works offline) or "local_llm" (Ollama).
    "news_backend": "rule_based",
    "news_llm_model": "gemma4:12b",
    "news_llm_url": "http://localhost:11434",
    # Cap how many (newest) articles per symbol get sent to the LLM, to bound
    # scan latency; the rest fall back to the fast rule-based read.
    "news_llm_max_articles": 15,
    # A news article only fires a BUY/SELL alert when it clears both gates.
    "news_min_importance": 70,
    "news_min_confidence": 75,
    # How far back to pull company news on each scan.
    "news_lookback_days": 7,
    # Article-to-company relevance filter (app.news_relevance): drops fetched
    # articles that aren't actually about the symbol before any scoring.
    "news_relevance_enabled": True,
    # Minimum relevance score (0-100) an article needs to be kept. 60 keeps
    # REVIEW-band pieces (e.g. "Nvidia vs AMD" comparisons where the company
    # is a main entity); raise to 80 for strict MATCH-only.
    "news_relevance_min_score": 60,
    # Market-wide buy discovery (Discover tab): scan general market news for
    # strong BUY signals on stocks outside holdings/watchlist and notify.
    "discovery_enabled": True,
}

DEFAULT_STATE = {
    "cash_available": 0.0,
    "holdings": [],  # [{symbol, shares, avg_cost}, ...]
    "watchlist": [],  # extra symbols to track without holding
    "settings": DEFAULT_SETTINGS,
    "alert_history": [],  # [{timestamp, symbol, strategy, action, message}, ...]
    "last_strategy_state": {},  # {"SYMBOL:strategy": "state"} for edge-triggering
    "last_universe_scan_ts": 0.0,  # unix ts of the last market-wide crossover sweep
    "intel_signal_state": {},  # {symbol: {position, streak}} — SignalPolicy hysteresis
    # Finnhub API key for the news engine. Stored here (local app-support dir),
    # never hardcoded in source, so it isn't committed anywhere.
    "finnhub_api_key": "",
    # Scored news signals, newest first: [{timestamp, symbol, signal, event_type,
    # importance, confidence, fundamental_impact, headline, url, source, reasoning}, ...]
    "news_history": [],
    # De-dupe key per already-notified news event, so the same article/event
    # doesn't re-alert on every scan cycle.
    "seen_news_keys": [],
    # {symbol: official company name} cache (Finnhub /stock/profile2), used by
    # the news relevance filter's name matching. Filled lazily, one lookup per
    # new symbol.
    "company_names": {},
    # Discover tab: past buy-idea records (newest first, capped) and the
    # per-story keys already notified about, so ideas don't re-alert.
    "discovery_history": [],
    "seen_discovery_keys": [],
    # Screener tab: user-saved filter presets {name: {filter_key: selection}}
    # and the filter/column setup from the last session so the tab reopens
    # exactly as it was left.
    "screener_presets": {},
    "screener_last_filters": {},
    "screener_hidden_columns": [],
    "screener_live": False,
    # Charts tab: user-defined custom indicators {name: {name, pane, steps}},
    # saved indicator layouts {name: [instances]}, and the last-session chart
    # setup (type/timeframe/active indicators) so the tab reopens as left.
    "chart_custom_indicators": {},
    "chart_layouts": {},
    "chart_last_state": {},
}


def load_state() -> dict:
    if not STATE_FILE.exists():
        return json.loads(json.dumps(DEFAULT_STATE))

    with open(STATE_FILE, "r") as f:
        state = json.load(f)

    # Backfill any keys added in later versions of the app.
    for key, default in DEFAULT_STATE.items():
        state.setdefault(key, default)
    for key, default in DEFAULT_SETTINGS.items():
        state["settings"].setdefault(key, default)

    return state


def watchlist_symbols(state: dict) -> list[str]:
    """Watchlist entries are dicts ({symbol, added_price, added_at}) as of the
    price-tracking feature, but may still be plain strings in an older save
    that hasn't been re-saved yet. Normalize to a flat list of symbols."""
    return [entry["symbol"] if isinstance(entry, dict) else entry for entry in state.get("watchlist", [])]


def save_state(state: dict) -> None:
    APP_SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_file = STATE_FILE.with_suffix(".tmp")
    with open(tmp_file, "w") as f:
        json.dump(state, f, indent=2)
    tmp_file.replace(STATE_FILE)
