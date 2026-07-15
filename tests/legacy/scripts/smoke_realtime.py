"""Offscreen smoke test for the real-time (day-trading) detail-chart update
path: fast in-place updates vs full rebuild, auto-follow-latest-bar, the live
toggle, and the throttled-stats/fast-poll cadence logic in ChartRefreshThread."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, "/Users/anirudh/AniTrades/StockAdvisorBot")

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QApplication

app = QApplication(sys.argv)
from app.ui import theme
theme.apply_theme(app)

from app.ui.detail_chart import DetailChartWidget
from app.ui.charts_tab import ChartRefreshThread
from app.chart_data import ChartBars, TIMEFRAMES

fails = []
def check(name, cond, d=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({d})" if d and not cond else ""))
    if not cond: fails.append(name)


def bars(n, seed=0, start_price=100.0):
    idx = pd.date_range("2024-06-03 09:30", periods=n, freq="1min")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    close = start_price + 2 * np.sin(t / 8) + rng.normal(0, 0.05, n).cumsum() * 0.05
    return pd.DataFrame({"Open": close - .05, "High": close + .1, "Low": close - .1,
                         "Close": close, "Volume": 1e5 + rng.random(n) * 1e4}, index=idx)


def cb(n, seed=0, start_price=100.0):
    b = bars(n, seed, start_price)
    return ChartBars("ZT", "1m", "intraday", b, float(b["Close"].iloc[-1]), start_price)


# --- 1. First load always does a full rebuild ---
w = DetailChartWidget()
w.resize(1000, 700)
w.set_symbol("ZT")
w.set_timeframe_kind("intraday")
w.set_active_indicators([{"key": "ema", "params": {"period": 9}},
                         {"key": "rsi", "params": {"period": 14}}])
w.set_data(cb(120, seed=1), None)
app.processEvents()
check("first load builds a price item", w._price_item is not None)
check("first load builds an rsi pane", len(w._osc_plots) == 1)
sig_after_first = w._built_signature

# --- 2. Same-structure poll uses the fast path (no full rebuild -> plot
# objects/instances stay identical) ---
old_price_plot = w.price_plot
old_volume_plot = w.volume_plot
old_osc_plot = w._osc_plots[0]
old_price_item = w._price_item
w.set_data(cb(121, seed=1), None)  # one more bar, same indicators/chart-type
app.processEvents()
check("fast update keeps the same price plot object", w.price_plot is old_price_plot)
check("fast update keeps the same volume plot object", w.volume_plot is old_volume_plot)
check("fast update keeps the same osc plot object", w._osc_plots[0] is old_osc_plot)
check("fast update keeps the same price item (in-place)", w._price_item is old_price_item)
check("bar count grew by one", len(w._bars) == 121)
check("signature unchanged across a data-only poll", w._built_signature == sig_after_first)

# --- 3. Auto-follow: viewer was at the live edge -> new bar stays in frame ---
n_before = 121
w.price_plot.setXRange(n_before - 30 - 0.5, n_before - 0.5, padding=0)  # at the right edge
app.processEvents()
x0_before, x1_before = w.price_plot.getViewBox().viewRange()[0]
w.set_data(cb(122, seed=1), None)
app.processEvents()
x0_after, x1_after = w.price_plot.getViewBox().viewRange()[0]
check("auto-follow shifts the window forward by the new bar",
      abs((x1_after - x1_before) - 1.0) < 0.05, f"{x1_before} -> {x1_after}")

# --- 4. Not following: viewer panned back into history -> view stays put ---
w.price_plot.setXRange(5, 35, padding=0)  # scrolled back to old bars
app.processEvents()
x0_before, x1_before = w.price_plot.getViewBox().viewRange()[0]
w.set_data(cb(123, seed=1), None)
app.processEvents()
x0_after, x1_after = w.price_plot.getViewBox().viewRange()[0]
check("panned-back view is left alone on a new bar",
      abs(x0_after - x0_before) < 0.05 and abs(x1_after - x1_before) < 0.05,
      f"{(x0_before, x1_before)} -> {(x0_after, x1_after)}")

# --- 5. Indicator values actually update (not just count) ---
before_vals = None
for group, render_pane in [(w._osc_items[0], None)]:
    for name, item in group["curves"].items():
        before_vals = item.yData.copy() if item.yData is not None else None
w.set_data(cb(124, seed=2, start_price=140.0), None)  # different price path
app.processEvents()
after_vals = None
for name, item in w._osc_items[0]["curves"].items():
    after_vals = item.yData
check("oscillator curve values change with new data",
      before_vals is not None and after_vals is not None
      and not np.allclose(before_vals[-5:], after_vals[-5:], equal_nan=True))

# --- 6. Structural change (chart type toggle) forces a full rebuild ---
old_price_plot2 = w.price_plot
w._on_chart_type_toggled("line")
app.processEvents()
check("chart-type change rebuilds (new price plot object)", w.price_plot is not old_price_plot2)
check("chart-type change updates the signature", w._built_signature[0] == "line")

# --- 7. Live-price line tracks the latest close and colors up/down ---
w2 = DetailChartWidget()
w2.set_symbol("ZT2")
w2.set_timeframe_kind("intraday")
rising = pd.DataFrame({"Open": [10, 11], "High": [10.5, 11.5], "Low": [9.5, 10.5],
                       "Close": [10, 11], "Volume": [1000, 1000]},
                      index=pd.date_range("2024-06-03 09:30", periods=2, freq="1min"))
w2.set_data(ChartBars("ZT2", "1m", "intraday", rising, 11.0, 10.0), None)
app.processEvents()
check("live line exists", w2._live_line is not None)
from PySide6.QtGui import QColor
check("live line sits at the latest close", abs(w2._live_line.value() - 11.0) < 1e-6)
check("live line is green on an up tick", w2._live_line.pen.color() == QColor(theme.GREEN))

# --- 8. Live toggle button reflects timeframe kind ---
w3 = DetailChartWidget()
w3.set_timeframe_kind("intraday")
check("live toggle enabled for intraday", w3.live_toggle.isEnabled())
w3.set_timeframe_kind("daily")
check("live toggle disabled for daily", not w3.live_toggle.isEnabled())

captured = []
w3.liveToggled.connect(lambda v: captured.append(v))
w3.set_timeframe_kind("intraday")
w3.live_toggle.setChecked(False)
app.processEvents()
check("toggling live emits liveToggled(False)", captured == [False])

# --- 9. ChartRefreshThread: fast cadence for live intraday detail, slow otherwise ---
rt = ChartRefreshThread()
rt.configure_detail("ZT", "1m")
check("fast timeout for live intraday detail", rt._next_timeout() == rt._DETAIL_LIVE_TIMEOUT)
rt.set_detail_live(False)
check("slow timeout when live is off", rt._next_timeout() == rt._GRID_TIMEOUT)
rt.set_detail_live(True)
rt.configure_detail("ZT", "1Y")
check("slow timeout for daily-kind detail even when live", rt._next_timeout() == rt._GRID_TIMEOUT)
rt.configure_grid(["AAPL"], "5m")
check("slow timeout in grid mode", rt._next_timeout() == rt._GRID_TIMEOUT)

# stats-throttling counter logic (pure, no network)
rt.configure_detail("ZT", "1m")
gen = rt._generation
due_flags = []
for _ in range(12):
    with rt._lock:
        if gen != rt._stats_generation:
            rt._stats_generation = gen
            rt._stats_due = 0
        rt._stats_due += 1
        due_flags.append(rt._stats_due == 1 or rt._stats_due % rt._DETAIL_STATS_EVERY == 0)
check("stats fetch fires on cycle 1", due_flags[0] is True)
check("stats fetch throttled (not every cycle)", due_flags.count(True) < len(due_flags))
check("stats fetch fires every Nth cycle", due_flags[rt._DETAIL_STATS_EVERY - 1] is True)

print()
print("FAILURES: " + str(fails) if fails else "ALL REALTIME TESTS PASS")
sys.exit(1 if fails else 0)
