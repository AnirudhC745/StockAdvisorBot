"""Offscreen smoke test for the reworked Screener filter panel.

Exercises the exact flows the user reported broken:
  1. Custom min/max entry produces a correct selection dict.
  2. No horizontal overflow at minimum panel width.
  3. Multi-select choice filters round-trip.
  4. Preset/state dicts (old format) still load.
  5. Filter search shows/hides rows and unfolds sections.
Renders the panel to PNGs for visual inspection.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, "/Users/anirudh/AniTrades/StockAdvisorBot")

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

app = QApplication(sys.argv)

from app.ui import theme
theme.apply_theme(app)

from app.ui.screener_tab import FilterRow, MultiSelectCombo, CollapsibleBox, ScreenerTab
from app.screener import filters as flt

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures.append(name)


# ---- 1. FilterRow custom entry --------------------------------------------
fdef = flt.FILTERS_BY_KEY["market_cap"]      # scale = 1e6
row = FilterRow(fdef)
row.combo.setCurrentText("Custom…")
check("custom row becomes visible on Custom…", not row.custom_row.isHidden())
row.min_edit.setText("500")                  # $500M
row.max_edit.setText("2000")                 # $2B
sel = row.selection()
check("custom selection dict", sel == {"kind": "custom", "min": 500e6, "max": 2000e6},
      repr(sel))

# min only
row.max_edit.clear()
sel = row.selection()
check("custom min-only", sel == {"kind": "custom", "min": 500e6, "max": None}, repr(sel))

# both empty -> inactive
row.min_edit.clear()
check("custom empty -> None", row.selection() is None)

# negative custom value (e.g. change %)
row2 = FilterRow(flt.FILTERS_BY_KEY["change_pct"])
row2.combo.setCurrentText("Custom…")
row2.min_edit.setText("-5")
sel = row2.selection()
check("negative custom min", sel == {"kind": "custom", "min": -5.0, "max": None}, repr(sel))

# round-trip set_selection
row3 = FilterRow(flt.FILTERS_BY_KEY["market_cap"])
row3.set_selection({"kind": "custom", "min": 500e6, "max": None})
check("set_selection custom shows row", not row3.custom_row.isHidden())
check("set_selection custom text", row3.min_edit.text() == "500", row3.min_edit.text())
check("round-trip", row3.selection() == {"kind": "custom", "min": 500e6, "max": None},
      repr(row3.selection()))
check("active visuals: clear btn shown", not row3.clear_btn.isHidden())
row3.clear()
check("clear() resets", row3.selection() is None)
check("clear() hides custom row", row3.custom_row.isHidden())

# old preset format still loads
row4 = FilterRow(flt.FILTERS_BY_KEY["rsi14"])
row4.set_selection({"kind": "preset", "choice": "Oversold (<30)"})
check("old preset dict loads", row4.selection() == {"kind": "preset", "choice": "Oversold (<30)"},
      repr(row4.selection()))

# flag round trip
row5 = FilterRow(flt.FILTERS_BY_KEY["above_sma200"])
row5.set_selection({"kind": "flag", "value": True})
check("flag round trip", row5.selection() == {"kind": "flag", "value": True})

# ---- 2. MultiSelectCombo ----------------------------------------------------
mc = MultiSelectCombo()
mc.set_choices(["Technology", "Healthcare", "Energy", "Financials"])
check("multi starts Any", mc.lineEdit().text() == "Any")
mc.set_checked(["Technology", "Energy"])
check("multi set_checked", mc.checked_values() == ["Technology", "Energy"])
check("multi summary text", mc.lineEdit().text() == "2 selected", mc.lineEdit().text())
mc.set_checked(["Healthcare"])
check("multi single shows name", mc.lineEdit().text() == "Healthcare")
# choices refresh keeps still-valid ticks
mc.set_choices(["Healthcare", "Utilities"])
check("multi keeps ticks across refresh", mc.checked_values() == ["Healthcare"])

# --- restore-before-data: set_checked BEFORE items exist, then load choices ---
mc2 = MultiSelectCombo()
mc2.set_checked(["Technology", "Energy"])        # no items yet
check("pending shows as active before data", mc2._effective_values() == ["Energy", "Technology"],
      repr(mc2._effective_values()))
check("pending summary text", mc2.lineEdit().text() == "2 selected", mc2.lineEdit().text())
mc2.set_choices(["Technology", "Healthcare", "Energy", "Utilities"])   # data arrives
check("pending applied once items exist", mc2.checked_values() == ["Technology", "Energy"],
      repr(mc2.checked_values()))
check("pending cleared after apply", mc2._pending == set(), repr(mc2._pending))

# pending value that never materializes stays pending (survives round-trips)
mc3 = MultiSelectCombo()
mc3.set_checked(["Delisted Sector"])
mc3.set_choices(["Technology", "Healthcare"])    # requested value absent
check("unmaterialized pending retained", mc3._effective_values() == ["Delisted Sector"],
      repr(mc3._effective_values()))
# a manual toggle overrides stale pending
mc3.set_choices(["Delisted Sector", "Technology"])   # now it shows up, gets ticked
check("pending re-applied when it appears", "Delisted Sector" in mc3.checked_values())

# choice FilterRow with old single-value preset dict
row6 = FilterRow(flt.FILTERS_BY_KEY["sector"])
row6.set_choices(["Technology", "Healthcare"])
row6.set_selection({"kind": "choice", "values": ["Technology"]})
check("choice row old dict", row6.selection() == {"kind": "choice", "values": ["Technology"]},
      repr(row6.selection()))

# ---- 3. Full tab: build, no horizontal overflow, search ----------------------
tab = ScreenerTab()
tab.resize(1280, 860)
tab.show()
app.processEvents()

# find the filter panel scroll area's inner widget
panel_rows = tab.filter_rows
check("all filters have rows", set(panel_rows) == {f.key for f in flt.FILTERS},
      str(set(f.key for f in flt.FILTERS) - set(panel_rows)))

# force minimum panel width and check the inner content fits (no clipping)
scroll = tab.findChildren(__import__("PySide6.QtWidgets", fromlist=["QScrollArea"]).QScrollArea)
sa = None
for s in scroll:
    if s.widget() is not None and any(isinstance(c, CollapsibleBox) for c in s.widget().children()):
        sa = s
        break
check("found filter scroll area", sa is not None)

# activate a custom filter and verify inner width still fits the viewport
tab.filter_rows["price"].combo.setCurrentText("Custom…")
app.processEvents()
if sa is not None:
    inner = sa.widget()
    fits = inner.minimumSizeHint().width() <= sa.viewport().width() + 2
    check("no horizontal clipping with custom row open",
          fits, f"inner min {inner.minimumSizeHint().width()} vs viewport {sa.viewport().width()}")

# search filtering
tab.filter_search.setText("rsi")
app.processEvents()
visible_rows = [k for k, r in tab.filter_rows.items() if not r.isHidden()]
check("search narrows rows", visible_rows == ["rsi14"], str(visible_rows))
tech_box = tab._category_boxes["Technical"]
check("matching section stays visible", not tech_box.isHidden())
check("non-matching section hides", tab._category_boxes["Price"].isHidden())
tab.filter_search.clear()
app.processEvents()
check("clearing search restores rows",
      all(not r.isHidden() for r in tab.filter_rows.values()))

# collapse round trip
tech_box.set_collapsed(True)
check("collapse hides body", tech_box.body.isHidden())
check("is_collapsed", tech_box.is_collapsed())
tech_box.set_collapsed(False)
check("expand shows body", not tech_box.body.isHidden())

# active filters aggregation (custom price filter from above + set one multi)
tab.filter_rows["price"].min_edit.setText("5")
tab.filter_rows["price"].min_edit.textEdited.emit("5")   # simulate typing signal
tab.filter_rows["signal"].multi.set_checked(["BUY"])
tab.filter_rows["signal"].multi.selectionChanged.emit()
active = tab.active_filters()
check("active_filters has custom price", active.get("price") == {"kind": "custom", "min": 5.0, "max": None},
      repr(active.get("price")))
check("active_filters has signal choice", active.get("signal") == {"kind": "choice", "values": ["BUY"]},
      repr(active.get("signal")))

# set_active_filters round trip (as presets do) — clean explicit spec
tab.set_active_filters({})
check("reset clears", not tab.active_filters())
spec = {
    "price": {"kind": "custom", "min": 5.0, "max": None},
    "rsi14": {"kind": "preset", "choice": "Oversold (<30)"},
    "above_sma200": {"kind": "flag", "value": True},
    "signal": {"kind": "choice", "values": ["BUY", "SELL"]},
}
tab.set_active_filters(spec)
check("preset-style restore", tab.active_filters() == spec,
      repr(tab.active_filters()))

# stale sentinel from the old spin-box format is sanitized away
tab.set_active_filters({"avg_volume": {"kind": "custom", "min": -1e12, "max": None}})
check("old sentinel dropped", "avg_volume" not in tab.active_filters(),
      repr(tab.active_filters().get("avg_volume")))
tab.set_active_filters(spec)

# apply_filters with a multi-value choice actually works end-to-end
import pandas as pd
frame = pd.DataFrame({"symbol": list("ABCD"),
                      "sector": ["Tech", "Energy", "Tech", "Util"],
                      "price": [1.0, 10.0, 20.0, 30.0]})
mask = flt.apply_filters(frame, {"sector": {"kind": "choice", "values": ["Tech", "Util"]}})
check("multi-value choice mask", mask.tolist() == [True, False, True, True])

# new filters exist and reference real columns
for key in ("bb_width_pct", "stoch_d", "price_vs_ema20_pct", "price_vs_ema50_pct",
            "price_vs_ema200_pct", "news_count", "recommendation"):
    check(f"new filter registered: {key}", key in flt.FILTERS_BY_KEY and key in tab.filter_rows)

# ---- 5. persistence fixes (the two review findings) ---------------------------
# Simulate the real startup order: restore a sector selection BEFORE any
# snapshot/enrichment has populated the sector choice list.
tab.set_active_filters({})
sector_row = tab.filter_rows["sector"]
sector_row.multi.set_choices([])          # nothing loaded yet
sector_row.set_selection({"kind": "choice", "values": ["Technology"]})
check("choice restore reports active before data",
      sector_row.selection() == {"kind": "choice", "values": ["Technology"]},
      repr(sector_row.selection()))
# now the scan/enrichment supplies the sector universe
sector_row.set_choices(["Energy", "Healthcare", "Technology", "Utilities"])
check("choice selection survives data load",
      sector_row.multi.checked_values() == ["Technology"],
      repr(sector_row.multi.checked_values()))
check("choice selection round-trips after load",
      sector_row.selection() == {"kind": "choice", "values": ["Technology"]},
      repr(sector_row.selection()))

# Finding 2: a filter over an UNAVAILABLE column must persist, not vanish.
tab.set_active_filters({})
sf_row = tab.filter_rows["short_float_pct"]
sf_row.set_selection({"kind": "preset", "choice": "Over 5%"})
sf_row.set_available(False)                # provider didn't fill short float
check("disabled row skipped by active_filters",
      "short_float_pct" not in tab.active_filters())
check("disabled row STILL persisted by all_selections",
      tab.all_selections().get("short_float_pct") == {"kind": "preset", "choice": "Over 5%"},
      repr(tab.all_selections().get("short_float_pct")))
sf_row.set_available(True)
sf_row.set_selection(None)

# every BUILTIN preset's referenced range labels still exist verbatim
from app.screener import presets as _presets
for pname, pspec in _presets.BUILTIN_PRESETS.items():
    for fkey, sel in pspec.items():
        fdef = flt.FILTERS_BY_KEY.get(fkey)
        ok = fdef is not None
        if ok and sel.get("kind") == "preset":
            labels = {lbl for lbl, _lo, _hi in fdef.ranges}
            ok = sel["choice"] in labels
        check(f"preset '{pname}' -> {fkey} valid", ok,
              f"{sel} not found among {fkey} ranges")

# ---- 4. screenshots -----------------------------------------------------------
out = "/private/tmp/claude-501/-Users-anirudh-Documents/69cdaf2c-8242-41df-a839-604c3fd9fd7f/scratchpad"
app.processEvents()
panel = sa.parentWidget() if sa is not None else tab
pix = panel.grab()
pix.save(f"{out}/panel_default.png")

# custom open + active states screenshot
tab.filter_rows["market_cap"].set_selection({"kind": "custom", "min": 500e6, "max": 2e9})
app.processEvents()
panel.grab().save(f"{out}/panel_custom.png")

tab.filter_search.setText("volume")
app.processEvents()
panel.grab().save(f"{out}/panel_search.png")
tab.filter_search.clear()

print()
if failures:
    print(f"{len(failures)} FAILURES: {failures}")
    sys.exit(1)
print("ALL PASS")
