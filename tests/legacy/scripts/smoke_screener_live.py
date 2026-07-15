"""Offscreen smoke test for the Screener's live (day-trading) auto-refresh:
targeted subset merge-in-place, scroll/selection preservation, cap + toggle
gating (tab UI logic), plus the scanner.scan(persist=False, fresh_seconds=...)
subset path (no network -- fake provider + monkeypatched store)."""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, "/Users/anirudh/AniTrades/StockAdvisorBot")

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QApplication

app = QApplication(sys.argv)
from app.ui import theme
theme.apply_theme(app)

import app.storage as storage
storage.STATE_FILE = Path(tempfile.mkdtemp()) / "state.json"

fails = []
def check(name, cond, d=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({d})" if d and not cond else ""))
    if not cond: fails.append(name)


# =====================================================================
# Part A -- scanner subset path (fake provider, monkeypatched store)
# =====================================================================
import app.screener.scanner as sc
from app.screener import store, indicators

def _daily(n=60, base=100.0):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    close = base + np.linspace(0, 5, n)
    return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1e6}, index=idx)

import time as _time
SYMS = ["AAA", "BBB"]

# One shard holding both symbols, fetched 60s ago.
_shard = {"bars": {s: _daily() for s in SYMS},
          "fetched_at": {s: _time.time() - 60 for s in SYMS}}
_download_calls = []

sc._benchmark_close = lambda provider: None
store.group_by_shard = lambda symbols: {0: [s for s in symbols if s in SYMS]}
store.load_shard = lambda sid: _shard
store.save_shard = lambda sid, shard: None
store.load_profiles = lambda: {}
_saved = {"count": 0}
store.save_snapshot = lambda df: _saved.__setitem__("count", _saved["count"] + 1)
sc.merge_profiles = lambda table, profiles: table
indicators.snapshot = lambda bars, benchmark_close=None: {
    "price": float(bars["Close"].iloc[-1]), "change_pct": 1.23, "volume": 1e6}

def _fake_download(provider, shard, full, topup):
    _download_calls.append((tuple(full), tuple(topup)))
sc._download_shard = _fake_download

ident = [{"symbol": s, "name": s, "exchange": "NASDAQ"} for s in SYMS]

# fresh_seconds=30 with 60s-old bars -> should re-download; persist=False -> no save
_download_calls.clear(); _saved["count"] = 0
table = sc.scan(symbols=ident, provider=object(), fresh_seconds=30, persist=False)
check("subset scan returns a row per symbol", len(table) == 2, str(len(table)))
check("short fresh window forces a download", len(_download_calls) == 1 and
      set(_download_calls[0][0]) | set(_download_calls[0][1]) == set(SYMS))
check("persist=False does NOT save the snapshot", _saved["count"] == 0)

# default fresh window (900s) with 60s-old bars -> trusted, no download
_download_calls.clear()
_shard["fetched_at"] = {s: _time.time() - 60 for s in SYMS}
sc.scan(symbols=ident, provider=object(), persist=True)
check("default fresh window skips the download", len(_download_calls) == 0)
check("persist=True saves the snapshot", _saved["count"] == 1)


# =====================================================================
# Part B -- ScreenerTab live UI logic (no worker/network)
# =====================================================================
from app.ui.screener_tab import ScreenerTab, LIVE_MAX_SYMBOLS
import app.ui.screener_tab as sttab

# The preview side-path isn't under test, and selecting rows below would
# otherwise launch a real PreviewWorker QThread (network fetch) that can
# still be running at interpreter exit -> "QThread: Destroyed while thread
# is still running" abort (exit 134). Neutralize it before construction.
ScreenerTab._request_preview = lambda self, symbol, timeframe: None

tab = ScreenerTab()

def snapshot(n, price0=10.0):
    syms = [f"S{i:04d}" for i in range(n)]
    return pd.DataFrame({
        "symbol": syms,
        "name": [f"Co {i}" for i in range(n)],
        "exchange": ["NASDAQ"] * n,
        "price": [price0 + i for i in range(n)],
        "change_pct": [0.0] * n,
        "volume": [1e6 + i for i in range(n)],
        "rsi14": [50.0] * n,
        "sector": ["Tech"] * n,           # PROFILE field -> must be protected
        "dollar_volume": [float((price0 + i) * (1e6 + i)) for i in range(n)],
        "last_updated": [1.0] * n,
    })

tab._adopt_snapshot(snapshot(20))
app.processEvents()
check("snapshot rows render in the model", tab.model.rowCount() == 20, str(tab.model.rowCount()))
check("news_count attached by adopt", "news_count" in tab._snapshot.columns)

# --- target set is capped and comes from the visible frame ---
tab._adopt_snapshot(snapshot(400))
app.processEvents()
targets = tab._live_target_symbols()
check("live target set capped at LIVE_MAX_SYMBOLS", len(targets) == LIVE_MAX_SYMBOLS, str(len(targets)))
check("targets carry identity fields", set(targets[0]) >= {"symbol", "name", "exchange"})

# --- merge in place: metrics update, identity/profile/news untouched ---
tab._adopt_snapshot(snapshot(20))
app.processEvents()
sym = tab.model.symbol_at(3)
_snap_i = tab._snapshot.set_index("symbol")
before_price = _snap_i.loc[sym, "price"]
before_name = _snap_i.loc[sym, "name"]
mini = pd.DataFrame({
    "symbol": [sym],
    "name": ["SHOULD NOT OVERWRITE"],
    "exchange": ["NYSE"],
    "price": [before_price + 99.0],
    "change_pct": [7.5],
    "volume": [5e6],
    "rsi14": [80.0],
    "sector": ["SHOULD NOT OVERWRITE"],
    "last_updated": [_time.time()],
})
tab._on_live_rows(mini)
app.processEvents()
row = tab._snapshot.set_index("symbol").loc[sym]
check("live merge updates price", abs(row["price"] - (before_price + 99.0)) < 1e-6)
check("live merge updates change_pct", abs(row["change_pct"] - 7.5) < 1e-6)
check("live merge leaves company name intact", row["name"] == before_name)
check("live merge leaves exchange intact", row["exchange"] == "NASDAQ")
check("live merge does NOT clobber profile column (sector)", row["sector"] == "Tech")
check("row count unchanged after merge", len(tab._snapshot) == 20)

# --- scroll + selection preserved across a live tick ---
tab._adopt_snapshot(snapshot(200))
app.processEvents()
tab.table.selectRow(5)
sel_sym = tab._selected_symbols()[0]
tab.table.verticalScrollBar().setValue(30)
app.processEvents()
saved_scroll = tab.table.verticalScrollBar().value()
mini2 = pd.DataFrame({"symbol": [sel_sym], "price": [999.0], "change_pct": [1.0],
                      "volume": [9e6], "rsi14": [55.0], "last_updated": [_time.time()]})
tab._on_live_rows(mini2)
app.processEvents()
check("selection preserved across live refresh", sel_sym in tab._selected_symbols(),
      str(tab._selected_symbols()))
check("scroll position preserved across live refresh",
      abs(tab.table.verticalScrollBar().value() - saved_scroll) <= 1,
      f"{saved_scroll} -> {tab.table.verticalScrollBar().value()}")

# --- toggle gating: _tick_live spawns a worker only when checked + snapshot present ---
# Monkeypatch the module symbol with a lightweight stand-in that records calls
# instead of launching a real thread / network fetch.
class _Recorder:
    made = []
    def __init__(self, symbols, parent=None):
        self.symbols = symbols
        _Recorder.made.append(self)
        self._conns = 0
    class _Sig:
        def connect(self, *a, **k): pass
    finished_ok = _Sig()
    failed = _Sig()
    def start(self): self.started = True
    def isRunning(self): return False

_orig_worker = sttab.LiveRefreshWorker
sttab.LiveRefreshWorker = _Recorder
try:
    tab._adopt_snapshot(snapshot(50))
    tab._live_worker = None
    # unchecked -> no worker
    tab.live_btn.setChecked(False)
    _Recorder.made.clear()
    tab._tick_live()
    check("unchecked live does not spawn a worker", len(_Recorder.made) == 0)
    # checked -> exactly one worker, with a capped identity list
    tab.live_btn.blockSignals(True); tab.live_btn.setChecked(True); tab.live_btn.blockSignals(False)
    tab._live_worker = None
    _Recorder.made.clear()
    tab._tick_live()
    check("checked live spawns one worker", len(_Recorder.made) == 1, str(len(_Recorder.made)))
    check("worker gets identity dicts", _Recorder.made and
          isinstance(_Recorder.made[0].symbols, list) and
          set(_Recorder.made[0].symbols[0]) >= {"symbol", "name", "exchange"})
finally:
    sttab.LiveRefreshWorker = _orig_worker

# --- hideEvent stops the timer; toggle off stops it too ---
from PySide6.QtGui import QHideEvent
tab.live_btn.blockSignals(True); tab.live_btn.setChecked(True); tab.live_btn.blockSignals(False)
tab._live_timer.start()
tab.hideEvent(QHideEvent())
check("hideEvent stops live polling", not tab._live_timer.isActive())

tab._on_live_toggled(False)
check("toggling live off stops the timer", not tab._live_timer.isActive())

tab._stop_live()

print()
print("FAILURES: " + str(fails) if fails else "ALL SCREENER-LIVE TESTS PASS")
sys.exit(1 if fails else 0)
