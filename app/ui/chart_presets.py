"""Charts-tab persistence: custom indicators, saved layouts, last-session state.

Mirrors app/screener/presets.py — small named helpers wrapping load_state/
save_state, plus a few built-in starting layouts. State lives in state.json under
chart_custom_indicators / chart_layouts / chart_last_state (see storage.py
DEFAULT_STATE), so schema growth stays additive.

  * custom indicators: {name: {"name","pane","steps"}}  (compiled by the registry)
  * layouts:           {name: [ {"key","params"}, ... ]}  (an active-indicator set)
  * last state:        {"chart_type","timeframe","indicators":[...]}
"""

from app.storage import load_state, save_state

# A few good default indicator sets, à la screener BUILTIN_PRESETS.
BUILTIN_LAYOUTS: dict[str, list[dict]] = {
    "Trend": [
        {"key": "ema", "params": {"period": 20}},
        {"key": "sma", "params": {"period": 50}},
        {"key": "sma", "params": {"period": 200}},
    ],
    "Momentum": [
        {"key": "rsi", "params": {"period": 14}},
        {"key": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
    ],
    "Volatility": [
        {"key": "bollinger", "params": {"period": 20, "num_std": 2.0}},
        {"key": "atr", "params": {"period": 14}},
    ],
    "Full technical": [
        {"key": "ema", "params": {"period": 20}},
        {"key": "sma", "params": {"period": 200}},
        {"key": "rsi", "params": {"period": 14}},
        {"key": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
        {"key": "adx", "params": {"period": 14}},
    ],
}


# ---- custom indicators ----------------------------------------------------

def user_custom_indicators(state: dict | None = None) -> dict[str, dict]:
    state = state or load_state()
    return dict(state.get("chart_custom_indicators", {}))


def save_custom_indicator(definition: dict) -> None:
    state = load_state()
    state.setdefault("chart_custom_indicators", {})[definition["name"]] = definition
    save_state(state)


def delete_custom_indicator(name: str) -> bool:
    state = load_state()
    customs = state.get("chart_custom_indicators", {})
    if name not in customs:
        return False
    del customs[name]
    save_state(state)
    return True


# ---- layouts --------------------------------------------------------------

def user_layouts(state: dict | None = None) -> dict[str, list]:
    state = state or load_state()
    return dict(state.get("chart_layouts", {}))


def all_layouts(state: dict | None = None) -> dict[str, list]:
    """Built-in layouts first, user layouts after (user names may shadow)."""
    merged = dict(BUILTIN_LAYOUTS)
    merged.update(user_layouts(state))
    return merged


def save_layout(name: str, instances: list[dict]) -> None:
    state = load_state()
    state.setdefault("chart_layouts", {})[name] = instances
    save_state(state)


def delete_layout(name: str) -> bool:
    state = load_state()
    layouts = state.get("chart_layouts", {})
    if name not in layouts:
        return False
    del layouts[name]
    save_state(state)
    return True


def is_builtin_layout(name: str) -> bool:
    return name in BUILTIN_LAYOUTS and name not in user_layouts()


# ---- last-session state ---------------------------------------------------

def load_last_state(state: dict | None = None) -> dict:
    state = state or load_state()
    return dict(state.get("chart_last_state", {}))


def save_last_state(chart_type: str, timeframe: str, instances: list[dict]) -> None:
    state = load_state()
    state["chart_last_state"] = {
        "chart_type": chart_type,
        "timeframe": timeframe,
        "indicators": instances,
    }
    save_state(state)
