"""Screener presets: built-in starting points + user-saved screens.

A preset is just a name -> {filter_key: selection} mapping (the same dicts
filters.apply_filters consumes), so saving/loading is trivial JSON in
state.json under "screener_presets".
"""

from app.storage import load_state, save_state

BUILTIN_PRESETS: dict[str, dict] = {
    "High Momentum": {
        "ret_1m_pct": {"kind": "preset", "choice": "Up 10%+"},
        "ret_3m_pct": {"kind": "preset", "choice": "Up 25%+"},
        "above_sma50": {"kind": "flag", "value": True},
        "rel_strength_3m_pct": {"kind": "preset", "choice": "Outperforming"},
        "avg_volume": {"kind": "preset", "choice": "Over 500K"},
        "price": {"kind": "preset", "choice": "Over $5"},
    },
    "Oversold Bounce": {
        "rsi14": {"kind": "preset", "choice": "Oversold (<30)"},
        "above_sma200": {"kind": "flag", "value": True},
        "avg_volume": {"kind": "preset", "choice": "Over 500K"},
        "price": {"kind": "preset", "choice": "Over $5"},
    },
    "Breakouts": {
        "breakout_20d": {"kind": "flag", "value": True},
        "rel_volume": {"kind": "preset", "choice": "Over 1.5x"},
        "avg_volume": {"kind": "preset", "choice": "Over 500K"},
        "price": {"kind": "preset", "choice": "Over $5"},
    },
    "Swing Setups": {
        "above_sma200": {"kind": "flag", "value": True},
        "rsi14": {"kind": "preset", "choice": "40 to 60"},
        "adx14": {"kind": "preset", "choice": "Trending (>25)"},
        "atr_pct": {"kind": "preset", "choice": "Over 2%"},
        "avg_volume": {"kind": "preset", "choice": "Over 1M"},
    },
    "Large Cap Leaders": {
        "market_cap": {"kind": "preset", "choice": "$10B+"},
        "above_sma200": {"kind": "flag", "value": True},
        "from_high_52w_pct": {"kind": "preset", "choice": "Within 10%"},
    },
    "Small Cap Value": {
        "market_cap": {"kind": "preset", "choice": "Small ($300M-$2B)"},
        "pe": {"kind": "preset", "choice": "Under 15"},
        "eps": {"kind": "preset", "choice": "Positive"},
    },
    "Low Float Movers": {
        "float_shares": {"kind": "preset", "choice": "Under 50M"},
        "rel_volume": {"kind": "preset", "choice": "Over 2x"},
        "change_pct": {"kind": "preset", "choice": "Up 5%+"},
    },
    "High Volume Today": {
        "rel_volume": {"kind": "preset", "choice": "Over 3x"},
        "volume": {"kind": "preset", "choice": "Over 1M"},
        "price": {"kind": "preset", "choice": "Over $1"},
    },
    "Gap Ups": {
        "gap_pct": {"kind": "preset", "choice": "Gap up 2%+"},
        "avg_volume": {"kind": "preset", "choice": "Over 500K"},
    },
    "News Scan Candidates": {
        # Feeder for the news/AI pipeline: liquid names moving on volume.
        "rel_volume": {"kind": "preset", "choice": "Over 2x"},
        "change_pct": {"kind": "preset", "choice": "Up 2%+"},
        "dollar_volume": {"kind": "preset", "choice": "Over $10M"},
        "score": {"kind": "preset", "choice": "Over 70 (bullish)"},
    },
}


def user_presets(state: dict | None = None) -> dict[str, dict]:
    state = state or load_state()
    return dict(state.get("screener_presets", {}))


def all_presets(state: dict | None = None) -> dict[str, dict]:
    """Built-ins first, user presets after (user names may shadow built-ins)."""
    merged = dict(BUILTIN_PRESETS)
    merged.update(user_presets(state))
    return merged


def save_preset(name: str, active_filters: dict) -> None:
    state = load_state()
    state.setdefault("screener_presets", {})[name] = active_filters
    save_state(state)


def delete_preset(name: str) -> bool:
    """Delete a user preset (built-ins can't be deleted, only shadowed)."""
    state = load_state()
    presets = state.get("screener_presets", {})
    if name not in presets:
        return False
    del presets[name]
    save_state(state)
    return True


def is_builtin(name: str) -> bool:
    return name in BUILTIN_PRESETS and name not in user_presets()
