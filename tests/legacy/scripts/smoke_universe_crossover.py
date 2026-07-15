"""Offscreen smoke test for the market-wide (universe) trend-crossover sweep in
the poller: the streamer over fake shards, silent first-run seeding (no alert
flood), transition-only alerts on later runs, notification cap + summary, the
15-min interval gate, and the scan_universe opt-in gate. No network, no macOS
notifications (both monkeypatched)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, "/Users/anirudh/AniTrades/StockAdvisorBot")

import numpy as np
import pandas as pd

import app.storage as storage
storage.STATE_FILE = Path(tempfile.mkdtemp()) / "state.json"

import app.poller as poller
from app.poller import PollerThread

fails = []
def check(name, cond, d=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({d})" if d and not cond else ""))
    if not cond: fails.append(name)


# --- capture notifications instead of firing real ones ---
sent = []
poller.send_macos_notification = lambda **kw: sent.append(kw)


def bars_crossing(above: bool, n=120):
    """Daily closes whose 20d SMA ends above (bullish) or below (bearish) 50d."""
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    t = np.arange(n)
    if above:                      # recent upswing -> short SMA > long SMA
        close = 100 + np.concatenate([np.linspace(0, -5, n // 2),
                                      np.linspace(-5, 25, n - n // 2)])
    else:                          # recent downswing -> short SMA < long SMA
        close = 100 + np.concatenate([np.linspace(0, 5, n // 2),
                                      np.linspace(5, -25, n - n // 2)])
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1e6}, index=idx)


# A fake universe: two symbols. We control their bars per "sweep".
UNIVERSE = [{"symbol": "AAA", "name": "Alpha", "exchange": "NASDAQ"},
            {"symbol": "BBB", "name": "Beta", "exchange": "NYSE"}]
_current_bars = {}   # symbol -> DataFrame, swapped between sweeps

def fake_stream(symbols=None, provider=None, fresh_seconds=None,
                progress_cb=None, cancel_cb=None):
    for ident in UNIVERSE:
        yield ident, _current_bars[ident["symbol"]]

# Patch the scanner used inside _poll_universe (imported lazily there).
from app.screener import scanner as real_scanner
real_scanner.stream_universe_bars = fake_stream

pt = PollerThread()

settings = dict(storage.DEFAULT_SETTINGS)
settings["scan_universe"] = True
settings["ma_short_window"] = 20
settings["ma_long_window"] = 50


def fresh_state():
    st = storage.load_state()
    st["last_strategy_state"] = {}
    st["alert_history"] = []
    st["last_universe_scan_ts"] = 0
    return st


# --- 1. First sweep seeds silently: no alerts even though both have a state ---
_current_bars = {"AAA": bars_crossing(True), "BBB": bars_crossing(False)}
st = fresh_state()
sent.clear()
pt._poll_universe(st, settings)
check("first sweep records baseline state for AAA",
      st["last_strategy_state"].get("AAA:moving_average") == "bullish")
check("first sweep records baseline state for BBB",
      st["last_strategy_state"].get("BBB:moving_average") == "bearish")
check("first sweep raises NO alerts (silent seed)", len(st["alert_history"]) == 0, str(len(st["alert_history"])))
check("first sweep sends NO notifications", len(sent) == 0, str(len(sent)))
check("first sweep stamps last_universe_scan_ts", st["last_universe_scan_ts"] > 0)

# --- 2. Second sweep, AAA flips bullish->bearish: exactly one SELL alert ---
_current_bars = {"AAA": bars_crossing(False), "BBB": bars_crossing(False)}
st["last_universe_scan_ts"] = 0   # bypass the interval gate for the test
sent.clear()
pt._poll_universe(st, settings)
check("transition produces one alert", len(st["alert_history"]) == 1, str(len(st["alert_history"])))
if st["alert_history"]:
    a = st["alert_history"][0]
    check("alert is for the flipped symbol AAA", a["symbol"] == "AAA", a["symbol"])
    check("alert action is SELL (bullish->bearish)", a["action"] == "SELL", a["action"])
    check("alert tagged market scope", a.get("scope") == "market")
    check("alert message notes market-wide", "market-wide" in a["message"])
check("BBB (no change) did not alert",
      all(a["symbol"] != "BBB" for a in st["alert_history"]))
check("one notification sent for the transition", len(sent) == 1, str(len(sent)))

# --- 3. Interval gate: a sweep too soon after the last is skipped ---
import time as _t
st["last_universe_scan_ts"] = _t.time()   # just scanned
_current_bars = {"AAA": bars_crossing(True), "BBB": bars_crossing(True)}  # would flip
before = len(st["alert_history"])
sent.clear()
pt._poll_universe(st, settings)
check("interval gate skips a too-soon sweep", len(st["alert_history"]) == before and not sent)

# --- 4. Notification cap + summary over many simultaneous flips ---
BIG = [{"symbol": f"U{i:03d}", "name": f"U{i}", "exchange": "NASDAQ"} for i in range(30)]
def big_stream(symbols=None, provider=None, fresh_seconds=None, progress_cb=None, cancel_cb=None):
    for ident in BIG:
        yield ident, _current_bars[ident["symbol"]]
real_scanner.stream_universe_bars = big_stream

st2 = fresh_state()
# seed everyone bearish silently
_current_bars = {u["symbol"]: bars_crossing(False) for u in BIG}
pt._poll_universe(st2, settings)
check("big first sweep seeds silently", len(st2["alert_history"]) == 0)
# now flip ALL 30 to bullish -> 30 BUY transitions
_current_bars = {u["symbol"]: bars_crossing(True) for u in BIG}
st2["last_universe_scan_ts"] = 0
sent.clear()
pt._poll_universe(st2, settings)
check("all 30 flips recorded in alert history", len(st2["alert_history"]) == 30, str(len(st2["alert_history"])))
check("notifications capped at UNIVERSE_NOTIFY_CAP + 1 summary",
      len(sent) == poller.UNIVERSE_NOTIFY_CAP + 1, str(len(sent)))
check("last notification is the overflow summary",
      sent and sent[-1]["title"].startswith("+") and "more market crossovers" in sent[-1]["title"])

# --- 5. Opt-out: _poll_once must not sweep when scan_universe is False ---
real_scanner.stream_universe_bars = fake_stream
called = {"n": 0}
_orig = pt._poll_universe
pt._poll_universe = lambda *a, **k: called.__setitem__("n", called["n"] + 1)
st3 = storage.load_state()
st3["settings"]["scan_universe"] = False
st3["settings"]["market_hours_only"] = False   # don't let market-closed short-circuit
st3["holdings"] = []
st3["watchlist"] = []
storage.save_state(st3)
pt._poll_once()
check("scan_universe=False does not run the market sweep", called["n"] == 0)
# and True does
st3["settings"]["scan_universe"] = True
storage.save_state(st3)
pt._poll_once()
check("scan_universe=True runs the market sweep", called["n"] == 1)
pt._poll_universe = _orig

print()
print("FAILURES: " + str(fails) if fails else "ALL UNIVERSE-CROSSOVER TESTS PASS")
sys.exit(1 if fails else 0)
