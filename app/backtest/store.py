"""Saved backtest strategies, persisted in state.json.

Each entry: {id, name, favorite, created, config (BacktestConfig dict),
summary (headline metrics of the last completed run)}. Summaries let the
Strategies view compare saved setups side-by-side without re-running them.
"""

import datetime
import uuid

from app.storage import load_state, save_state

_KEY = "backtest_strategies"


def list_strategies() -> list[dict]:
    entries = load_state().get(_KEY, [])
    # Favorites first, newest first within each group (two stable sorts).
    entries = sorted(entries, key=lambda e: e.get("created", ""), reverse=True)
    return sorted(entries, key=lambda e: not e.get("favorite", False))


def save_strategy(name: str, config: dict, summary: "dict | None" = None,
                  strategy_id: "str | None" = None) -> dict:
    state = load_state()
    entries = state.setdefault(_KEY, [])
    if strategy_id:
        for entry in entries:
            if entry["id"] == strategy_id:
                entry["name"] = name
                entry["config"] = config
                if summary is not None:
                    entry["summary"] = summary
                save_state(state)
                return entry
    entry = {
        "id": uuid.uuid4().hex[:12],
        "name": name,
        "favorite": False,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "summary": summary or {},
    }
    entries.append(entry)
    save_state(state)
    return entry


def duplicate_strategy(strategy_id: str) -> "dict | None":
    state = load_state()
    entries = state.setdefault(_KEY, [])
    for entry in entries:
        if entry["id"] == strategy_id:
            copy = dict(entry)
            copy["id"] = uuid.uuid4().hex[:12]
            copy["name"] = entry["name"] + " (copy)"
            copy["favorite"] = False
            copy["created"] = datetime.datetime.now().isoformat(timespec="seconds")
            entries.append(copy)
            save_state(state)
            return copy
    return None


def toggle_favorite(strategy_id: str) -> bool:
    state = load_state()
    for entry in state.get(_KEY, []):
        if entry["id"] == strategy_id:
            entry["favorite"] = not entry.get("favorite", False)
            save_state(state)
            return entry["favorite"]
    return False


def delete_strategy(strategy_id: str):
    state = load_state()
    state[_KEY] = [e for e in state.get(_KEY, []) if e["id"] != strategy_id]
    save_state(state)
