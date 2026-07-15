"""Offscreen smoke test for the pyqtgraph DetailChartWidget rewrite.

Exercises the public API both tabs use, plus indicator toggling, chart-type
switch, warm-up framing, and crosshair — asserting the expected pyqtgraph plot
items exist per active-indicator set. No network.
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, "/Users/anirudh/AniTrades/StockAdvisorBot")

import numpy as np
import pandas as pd
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPointF

app = QApplication(sys.argv)
from app.ui import theme
theme.apply_theme(app)

from app.ui.detail_chart import DetailChartWidget
from app.chart_data import ChartBars
import pyqtgraph as pg

failures = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


def make_bars(n, freq="B", start="2023-01-01"):
    idx = pd.date_range(start, periods=n, freq=freq)
    rng = np.random.default_rng(1)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + np.abs(rng.normal(0, 1, n))
    low = close - np.abs(rng.normal(0, 1, n))
    openp = close + rng.normal(0, 0.5, n)
    vol = rng.integers(1e5, 5e6, n).astype(float)
    return pd.DataFrame({"Open": openp, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def count_items(plot, cls):
    return sum(isinstance(it, cls) for it in plot.listDataItems() + plot.items)


w = DetailChartWidget()
w.resize(1200, 800)
w.show()
app.processEvents()

# --- loading placeholder ---
w.set_symbol("TEST")
w.set_timeframe_kind("daily")
w.set_loading()
check("loading shows placeholder page", w._chart_stack.currentIndex() == 0)

# --- data with warm-up + display window ---
bars = make_bars(500)                 # ~2y daily
cb = ChartBars("TEST", "1M", "daily", bars, price=float(bars["Close"].iloc[-1]),
               prev_close=float(bars["Close"].iloc[-2]), display_window=21)
w.set_data(cb, {"open": 100, "day_high": 110, "day_low": 90, "volume": 1e6,
                "market_cap": 5e9, "pe": 22.0})
app.processEvents()
check("data shows chart page", w._chart_stack.currentIndex() == 1)
check("price plot exists", w.price_plot is not None)
check("volume plot exists", w.volume_plot is not None)
check("no oscillator panes yet", len(w._osc_plots) == 0)

from app.charts.candlestick import CandlestickItem
n_candle = sum(isinstance(it, CandlestickItem) for it in w.price_plot.items)
check("candlestick item drawn", n_candle == 1, str(n_candle))

# initial x-range frames the display window (last 21 bars), warm-up off-frame
xr = w.price_plot.getViewBox().viewRange()[0]
check("x-range frames ~display window", xr[0] > 450 and xr[1] >= 498,
      f"xrange={xr}")

# --- toggle an overlay (EMA) — appears on price pane, no new pane ---
w.set_active_indicators([{"key": "ema", "params": {"period": 20}}])
app.processEvents()
n_lines = sum(isinstance(it, pg.PlotDataItem) for it in w.price_plot.items)
check("EMA overlay adds a line to price pane", n_lines >= 1, str(n_lines))
check("overlay does NOT add an oscillator pane", len(w._osc_plots) == 0)

# --- toggle an own-pane oscillator (RSI) — adds a pane ---
w.set_active_indicators([{"key": "ema", "params": {"period": 20}},
                         {"key": "rsi", "params": {"period": 14}}])
app.processEvents()
check("RSI adds one oscillator pane", len(w._osc_plots) == 1, str(len(w._osc_plots)))
# RSI pane has fixed 0-100 y-range
yr = w._osc_plots[0].getViewBox().viewRange()[1]
check("RSI pane y-range ~0..100", yr[0] <= 5 and yr[1] >= 95, f"yr={yr}")

# --- add MACD (own pane w/ histogram) → two panes ---
w.set_active_indicators([{"key": "ema", "params": {"period": 20}},
                         {"key": "rsi", "params": {"period": 14}},
                         {"key": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}}])
app.processEvents()
check("MACD adds a second oscillator pane", len(w._osc_plots) == 2, str(len(w._osc_plots)))
macd_pane = w._osc_plots[1]
n_bars_items = sum(isinstance(it, pg.BarGraphItem) for it in macd_pane.items)
check("MACD histogram is a BarGraphItem", n_bars_items >= 1, str(n_bars_items))

# --- total panes = price + volume + 2 osc = 4, all x-linked ---
check("4 panes total", len(w._all_plots) == 4, str(len(w._all_plots)))
linked = all(p.getViewBox().linkedView(0) is w.price_plot.getViewBox()
             for p in w._all_plots[1:])
check("volume + osc panes x-linked to price", linked)

# --- bottom pane shows time labels, others hidden ---
bottom = w._all_plots[-1]
check("time axis installed on bottom pane", w._time_axis is bottom.getAxis("bottom"))
check("bottom axis shows values", bottom.getAxis("bottom").style["showValues"] is True)
check("non-bottom price axis hides values",
      w.price_plot.getAxis("bottom").style["showValues"] is False)

# --- chart type switch to line, indicators persist ---
w._on_chart_type_toggled("line")
app.processEvents()
n_candle2 = sum(isinstance(it, CandlestickItem) for it in w.price_plot.items)
check("line mode removes candles", n_candle2 == 0, str(n_candle2))
check("line mode keeps oscillator panes", len(w._osc_plots) == 2)
w._on_chart_type_toggled("candlestick")
app.processEvents()

# --- clearing indicators removes panes ---
w.set_active_indicators([])
app.processEvents()
check("clearing removes all oscillator panes", len(w._osc_plots) == 0)
check("back to 2 panes", len(w._all_plots) == 2)

# --- crosshair: simulate a mouse move over the price pane ---
w.set_active_indicators([{"key": "rsi", "params": {"period": 14}}])
app.processEvents()
vb = w.price_plot.getViewBox()
scene_pt = vb.mapViewToScene(pg.Point(480, float(bars["Close"].iloc[480])))
w._on_mouse_moved(scene_pt)
app.processEvents()
check("crosshair vlines shown on hover", any(v.isVisible() for v in w._vlines))
check("crosshair label visible", w._cross_label.isVisible())
check("all panes get a crosshair vline", len(w._vlines) == len(w._all_plots))

# --- warm-up correctness: SMA200 finite in the display window ---
from app.charts import registry as reg
sma200 = reg.get_indicator("sma").compute(bars, {"period": 200})
tail_finite = np.isfinite(sma200.series[0].values[-21:]).all()
check("SMA200 fully populated over display window (warm-up fix)", tail_finite)

# --- error state ---
w.set_error("network down")
check("error shows placeholder", w._chart_stack.currentIndex() == 0)
check("error text set", "network down" in w._placeholder.text())

# --- timing: full rebuild with several indicators is fast (GUI-thread OK) ---
bars2 = make_bars(500)
cb2 = ChartBars("T2", "1Y", "daily", bars2, 100.0, 99.0, display_window=252)
w.set_data(cb2, None)
t0 = time.perf_counter()
w.set_active_indicators([
    {"key": "ema", "params": {"period": 20}},
    {"key": "sma", "params": {"period": 200}},
    {"key": "bollinger", "params": {"period": 20, "num_std": 2}},
    {"key": "rsi", "params": {"period": 14}},
    {"key": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}},
    {"key": "adx", "params": {"period": 14}},
])
app.processEvents()
dt = (time.perf_counter() - t0) * 1000
# Order-of-magnitude guard ONLY (typical ~110ms; observed up to ~1.3s when
# the machine is busy with sibling perf sweeps). Twice this budget flaked
# under load at tighter values — a default-suite smoke may only catch
# pathological regressions; real perf budgets live behind `pytest -m perf`.
check("6-indicator rebuild < 5s on GUI thread", dt < 5000, f"{dt:.0f}ms")
print(f"    (rebuild took {dt:.0f}ms)")

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL PASS")
