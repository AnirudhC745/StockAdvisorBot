"""Offscreen Phase 2 smoke: builder dialog round-trip, live preview, and the
indicator panel picking up a custom indicator (without touching real state)."""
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

from app.ui.custom_indicator_dialog import CustomIndicatorDialog
from app.charts import custom_eval as ce
import pyqtgraph as pg

fails = []
def check(name, cond, d=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({d})" if d and not cond else ""))
    if not cond: fails.append(name)


def bars(n=260):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    t = np.arange(n)
    close = 100 + 8 * np.sin(t / 12) + t * 0.04
    return pd.DataFrame({"Open": close - .5, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1e6 + 0 * t}, index=idx)


# --- 1. Build a pipeline in the dialog programmatically, check to_step ---
dlg = CustomIndicatorDialog(sample_bars=bars())
dlg.name_edit.setText("EMA Spread")
dlg.pane_combo.setCurrentIndex(dlg.pane_combo.findData("own"))
# step 0: EMA(9) of close
r0 = dlg._add_row(ce.BLOCKS_BY_TYPE["ema"])
r0._param_edits["period"].setText("9")
r0.input_combo.setCurrentIndex(r0.input_combo.findData("close"))
# step 1: EMA(21) of close
r1 = dlg._add_row(ce.BLOCKS_BY_TYPE["ema"])
r1._param_edits["period"].setText("21")
r1.input_combo.setCurrentIndex(r1.input_combo.findData("close"))
# step 2: math step0 - step1
r2 = dlg._add_row(ce.BLOCKS_BY_TYPE["math"])
r2.input_combo.setCurrentIndex(r2.input_combo.findData("step:0"))
r2.op_combo.setCurrentIndex(r2.op_combo.findText("-"))
r2.operand_combo.setCurrentIndex(r2.operand_combo.findData("step:1"))
app.processEvents()

steps = dlg.steps()
check("3 steps captured", len(steps) == 3, str(len(steps)))
check("step0 is ema/9/close", steps[0] == {"type": "ema", "params": {"period": 9}, "input": "close"}, str(steps[0]))
check("step2 math references step0 & step1",
      steps[2]["input"] == "step:0" and steps[2]["params"]["op"] == "-"
      and steps[2]["params"]["operand"] == {"kind": "ref", "value": "step:1"}, str(steps[2]))

# evaluate matches a direct EMA9-EMA21
import app.screener.indicators as ind
b = bars()
got = ce.evaluate_pipeline(steps, b, pane="own", name="EMA Spread").series[0].values
exp = (ind.ema(b["Close"], 9) - ind.ema(b["Close"], 21)).to_numpy()
check("dialog pipeline evaluates correctly", np.allclose(got[25:], exp[25:], equal_nan=True))

# --- 2. Live preview populated ---
dlg._update_preview()
app.processEvents()
n_items = sum(isinstance(it, pg.PlotDataItem) for it in dlg.preview.getPlotItem().items)
check("preview draws the pipeline line", n_items >= 1, str(n_items))

# --- 3. Save produces a clean definition ---
dlg._on_save()
defn = dlg.definition()
check("definition returned on save", defn is not None)
check("definition shape", defn and defn["name"] == "EMA Spread" and defn["pane"] == "own"
      and len(defn["steps"]) == 3)

# --- 4. Round-trip: load the definition into a fresh dialog, steps() matches ---
dlg2 = CustomIndicatorDialog(sample_bars=bars(), definition=defn)
app.processEvents()
check("loaded dialog reproduces steps", dlg2.steps() == defn["steps"], str(dlg2.steps()))

# --- 5. Reorder: move step2 up, indices/refs stay consistent ---
dlg3 = CustomIndicatorDialog(sample_bars=bars())
a = dlg3._add_row(ce.BLOCKS_BY_TYPE["ema"]); a._param_edits["period"].setText("9")
bb = dlg3._add_row(ce.BLOCKS_BY_TYPE["sma"]); bb._param_edits["period"].setText("50")
dlg3._move_row(bb, -1)   # move sma above ema
app.processEvents()
check("reorder swaps step order", dlg3.steps()[0]["type"] == "sma", str([s["type"] for s in dlg3.steps()]))

# --- 6. Panel picks up a custom via reload (monkeypatch registry, no real state) ---
from app.charts import registry as reg
from app.ui.indicator_panel import IndicatorPanel

_orig = reg.user_indicators
def fake_user(state=None):
    return {"custom:EMA Spread": reg._custom_spec(defn)}
reg.user_indicators = fake_user
try:
    panel = IndicatorPanel()
    panel.reload()
    app.processEvents()
    cat_idx = panel.catalog.findData("custom:EMA Spread")
    check("custom appears in the catalog after reload", cat_idx >= 0, str(cat_idx))
    check("custom listed under Custom category",
          cat_idx >= 0 and panel.catalog.itemText(cat_idx).startswith("Custom:"))
    # enabling it (via set_state) yields an active instance
    panel.set_state([{"key": "custom:EMA Spread", "params": {}}])
    app.processEvents()
    check("enabling custom yields active instance",
          any(i["key"] == "custom:EMA Spread" for i in panel.active_instances()))
finally:
    reg.user_indicators = _orig

# --- 7. custom renders on the real detail chart via the shared path ---
from app.ui.detail_chart import DetailChartWidget
from app.chart_data import ChartBars
reg.user_indicators = fake_user
try:
    w = DetailChartWidget(); w.resize(1000, 700)
    w.set_symbol("X"); w.set_timeframe_kind("daily")
    w.set_data(ChartBars("X", "1Y", "daily", b, float(b["Close"].iloc[-1]),
                         float(b["Close"].iloc[-2]), display_window=252), None)
    w.set_active_indicators([{"key": "custom:EMA Spread", "params": {}}])
    app.processEvents()
    check("custom indicator renders as its own pane", len(w._osc_plots) == 1, str(len(w._osc_plots)))
finally:
    reg.user_indicators = _orig

print()
print("FAILURES: " + str(fails) if fails else "ALL PHASE-2 TESTS PASS")
sys.exit(1 if fails else 0)
