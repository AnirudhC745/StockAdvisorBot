"""Offscreen Phase 3 smoke: layouts, custom-indicator persistence, and
last-session restore — all against an isolated temp state file."""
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

# Isolate persistence to a throwaway file (load/save reference the module global).
import app.storage as storage
_tmp = Path(tempfile.mkdtemp()) / "state.json"
storage.STATE_FILE = _tmp

from app.ui import chart_presets as cp
from app.charts import registry as reg
from app.ui.indicator_panel import IndicatorPanel
from app.ui.detail_chart import DetailChartWidget
from app.chart_data import ChartBars

fails = []
def check(name, cond, d=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({d})" if d and not cond else ""))
    if not cond: fails.append(name)


def bars(n=300):
    idx = pd.date_range("2023-01-01", periods=n, freq="B")
    t = np.arange(n); close = 100 + 6 * np.sin(t / 10) + t * 0.03
    return pd.DataFrame({"Open": close - .3, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1e6 + 0 * t}, index=idx)


# --- built-in layouts exist ---
check("built-in layouts present", set(cp.BUILTIN_LAYOUTS) <= set(cp.all_layouts()))
check("Trend layout has 3 MAs", len(cp.all_layouts()["Trend"]) == 3)

# --- save & apply a user layout via the panel ---
panel = IndicatorPanel()
panel.set_state([{"key": "rsi", "params": {"period": 14}},
                 {"key": "macd", "params": {"fast": 12, "slow": 26, "signal": 9}}])
cp.save_layout("My Momentum", panel.active_instances())
check("user layout persisted", "My Momentum" in cp.user_layouts())
panel._reload_layouts()
# apply the built-in Trend layout through the combo
panel.layout_combo.setCurrentText("Trend")
panel._on_layout_picked(panel.layout_combo.currentIndex())
app.processEvents()
active_keys = sorted(i["key"] for i in panel.active_instances())
check("applying Trend layout sets its indicators", active_keys == ["ema", "sma", "sma"], str(active_keys))

# --- delete a user layout; built-ins protected ---
check("user layout deletes", cp.delete_layout("My Momentum"))
check("built-in not deletable", cp.is_builtin_layout("Trend"))

# --- custom indicator persists and compiles from the registry ---
defn = {"name": "Close Slope", "pane": "own", "steps": [
    {"type": "roc", "params": {"period": 5}, "input": "close"}]}
cp.save_custom_indicator(defn)
check("custom persisted", "Close Slope" in cp.user_custom_indicators())
customs = reg.user_indicators()
check("registry compiles persisted custom", "custom:Close Slope" in customs)

# --- last-session restore round-trip through a real widget ---
w = DetailChartWidget()
w.set_symbol("ZZZ"); w.set_timeframe_kind("daily")
w._on_chart_type_toggled("line")
w.set_active_indicators([{"key": "bollinger", "params": {"period": 20, "num_std": 2.0}},
                         {"key": "adx", "params": {"period": 14}}])
w._timeframe = "1Y"
w.persist_state()
saved = cp.load_last_state()
check("last state saved chart_type", saved.get("chart_type") == "line")
check("last state saved indicators",
      sorted(i["key"] for i in saved.get("indicators", [])) == ["adx", "bollinger"])

# a NEW widget restores that state on construction
w2 = DetailChartWidget()
app.processEvents()
check("new widget restores chart type", w2._chart_type == "line")
restored = sorted(i["key"] for i in w2.active_indicators())
check("new widget restores indicators", restored == ["adx", "bollinger"], str(restored))
check("restored chart-type toggle reflects it", w2.chart_type_toggle.active() == "line")

# restored indicators actually render once data arrives
w2.set_data(ChartBars("ZZZ", "1Y", "daily", bars(), 100.0, 99.0, display_window=252), None)
app.processEvents()
check("restored ADX renders as a pane", len(w2._osc_plots) == 1, str(len(w2._osc_plots)))

print()
print("FAILURES: " + str(fails) if fails else "ALL PHASE-3 TESTS PASS")
sys.exit(1 if fails else 0)
