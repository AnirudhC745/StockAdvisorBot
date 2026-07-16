"""Milestone 8 integration gates: the poller's intel-alert pass against a
fake PIT store, and the Screener's score-merge + explain-bar path
(offscreen Qt)."""

import datetime
import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ---- poller intel alerts -----------------------------------------------------------

@pytest.fixture
def intel_pit(tmp_path, monkeypatch):
    """Point APP_SUPPORT_DIR consumers at a temp intel store with scores."""
    import app.storage as storage

    monkeypatch.setattr(storage, "APP_SUPPORT_DIR", tmp_path)
    from app.intel.data.pit import PointInTimeStore

    pit = PointInTimeStore(tmp_path / "intel")
    return pit


def write_scores(pit, scores: dict):
    frame = pd.DataFrame({"intel_score": pd.Series(scores)})
    frame.index.name = "symbol"
    pit.append(frame, dataset="scores", as_of=datetime.date.today(),
               key="composite")


def make_state(watch=("AAPL", "NVDA")):
    from app.storage import load_state

    state = load_state()
    state["watchlist"] = [{"symbol": s, "added_price": None,
                           "added_at": "2026-01-01"} for s in watch]
    state["settings"]["intel_alerts_enabled"] = True
    state["settings"]["intel_min_persistence"] = 2
    return state


def run_intel_pass(state, notifications):
    from app.poller import PollerThread

    poller = PollerThread()
    alerts = []
    poller.alert_triggered.connect(alerts.append)
    symbols = [w["symbol"] for w in state["watchlist"]]
    poller._check_intel_signals(state, state["settings"], symbols)
    return alerts


def test_poller_intel_alert_edge_trigger(intel_pit, monkeypatch):
    sent = []
    import app.poller as poller_mod

    monkeypatch.setattr(poller_mod, "send_macos_notification",
                        lambda **kw: sent.append(kw))
    write_scores(intel_pit, {"AAPL": 90.0, "NVDA": 55.0, "TSLA": 99.0})

    state = make_state()
    assert run_intel_pass(state, sent) == []            # streak 1 of 2: silent
    alerts = run_intel_pass(state, sent)                # streak 2: fires
    assert [a["symbol"] for a in alerts] == ["AAPL"]
    assert alerts[0]["action"] == "BUY"
    assert alerts[0]["strategy"] == "intel_score"
    assert state["alert_history"][0]["symbol"] == "AAPL"
    assert sent and sent[-1]["title"] == "BUY: AAPL"
    # TSLA scored 99 but isn't watched -> never alerted.
    assert all(a["symbol"] != "TSLA" for a in alerts)
    # Third pass: already in position, no repeat.
    assert run_intel_pass(state, sent) == []


def test_poller_intel_disabled_or_empty_is_silent(intel_pit, monkeypatch):
    import app.poller as poller_mod

    monkeypatch.setattr(poller_mod, "send_macos_notification",
                        lambda **kw: pytest.fail("must not notify"))
    state = make_state()
    # No scores persisted at all -> quiet no-op.
    assert run_intel_pass(state, []) == []


# ---- Screener UI merge + explain bar -------------------------------------------------

def test_screener_merges_scores_and_explains(qt_app, tmp_path, monkeypatch):
    import app.screener.store as store
    from app.intel.data.bars import BarStore

    monkeypatch.setattr(store, "_bar_store", BarStore(root=tmp_path / "bars"))
    monkeypatch.setattr(store, "SNAPSHOT_FILE", tmp_path / "snapshot.pkl")
    monkeypatch.setattr(store, "PROFILES_FILE", tmp_path / "profiles.pkl")

    from app.ui.screener_tab import ScreenerTab

    tab = ScreenerTab()
    snapshot = pd.DataFrame({
        "symbol": ["AAA", "BBB"], "name": ["Alpha", "Beta"],
        "exchange": ["NASDAQ", "NYSE"], "price": [10.0, 20.0],
        "change_pct": [1.0, -1.0], "volume": [1e6, 2e6],
        "dollar_volume": [1e7, 4e7], "last_updated": [1.0, 1.0],
    })
    tab._adopt_snapshot(snapshot, announce=False)

    from app.intel.scoring.explain import Contribution, ScoreCard

    card = ScoreCard(
        symbol="AAA", as_of=pd.Timestamp("2026-07-10"),
        total=82.0, total_unclipped=82.0,
        pillars=(Contribution(
            name="technical", weight=1.0, points=32.0,
            children=(Contribution(name="rsi14", weight=1.0, points=32.0,
                                   raw=61.0, normalized=2.1),)),))
    tab._on_intel_done({"AAA": 82.0, "BBB": 44.0}, {"AAA": card}, "test sweep")

    frame = tab.model.frame()
    assert "intel_score" in frame.columns
    merged = dict(zip(frame["symbol"], frame["intel_score"]))
    assert merged["AAA"] == 82.0 and merged["BBB"] == 44.0

    tab._update_intel_explain("AAA")
    assert tab.intel_explain.isVisibleTo(tab)
    assert "82" in tab.intel_explain.text()
    assert "rsi14" in tab.intel_explain.text()
    assert "technical" in tab.intel_explain.toolTip()

    tab._update_intel_explain(None)
    assert not tab.intel_explain.isVisibleTo(tab)

    tab.shutdown()


@pytest.fixture(scope="module")
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
