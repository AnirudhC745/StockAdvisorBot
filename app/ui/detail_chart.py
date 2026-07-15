"""Full detail chart, rebuilt on pyqtgraph.

A GraphicsLayoutWidget stacks x-linked panes: price (candles or line + any
price-pane overlays), volume, then one sub-pane per active oscillator indicator
(RSI, MACD, …). All panes share the x-axis, so zoom/pan/crosshair sync for free.
Indicators come from app/charts/registry (built-in now, custom later) and are
computed here from the already-fetched bars, so toggling one is instant — no
refetch. Bars carry warm-up history (see chart_data.fetch_detail_bars); the view
frames the requested window by default but the earlier bars stay pan-reachable
and keep long-lookback indicators (SMA200, …) fully populated.

Public API is unchanged so both the Charts tab and Search tab keep working:
set_symbol / set_timeframe_kind / set_loading / set_error / set_data, the
back_btn / title_label attributes, and backRequested / chartTypeChanged /
timeframeChanged signals.
"""

import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.charts import registry as reg
from app.charts.candlestick import CandlestickItem
from app.charts.timeaxis import BarTimeAxis
from app.ui import theme
from app.ui.indicator_panel import IndicatorPanel
from app.ui.segmented_toggle import SegmentedToggle

TIMEFRAME_ORDER = ["1m", "5m", "15m", "1h", "1D", "1W", "1M", "3M", "1Y", "5Y"]

pg.setConfigOptions(antialias=True, background=theme.BG, foreground=theme.TEXT)

_VOLUME_PANE_H = 90
_OSC_PANE_H = 130


def _fmt_compact(n):
    if n is None:
        return "—"
    n = float(n)
    sign = "-" if n < 0 else ""
    n = abs(n)
    for cutoff, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= cutoff:
            return f"{sign}${n / cutoff:.2f}{suffix}"
    return f"{sign}${n:.2f}"


def _fmt_vol(n):
    if n is None:
        return None
    n = float(n)
    for cutoff, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= cutoff:
            return f"{n / cutoff:.1f}{suffix}"
    return f"{n:.0f}"


def _fmt_price(v):
    if v is None:
        return "—"
    return f"{float(v):,.2f}"


class DetailChartWidget(QWidget):
    backRequested = Signal()
    chartTypeChanged = Signal(str)
    timeframeChanged = Signal(str)
    liveToggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._chart_bars = None
        self._bars = None                 # full DataFrame incl. warm-up
        self._key_stats = None
        self._kind = "intraday"
        self._chart_type = "candlestick"
        self._timeframe = "5m"
        self._display_window = None
        self._active = []                 # [{"key","params"}]

        self._x = None
        self.price_plot = None
        self.volume_plot = None
        self._osc_plots = []
        self._vlines = []
        self._hline = None
        self._time_axis = None
        self._all_plots = []

        # Refs kept from the last full _rebuild() so a same-structure data poll
        # can update existing pyqtgraph items in place (_apply_new_bars) instead
        # of clearing and redrawing the whole scene -- avoids flicker when
        # polling every few seconds in live mode.
        self._price_item = None
        self._volume_item = None
        self._overlay_items = []
        self._osc_items = []
        self._built_signature = None
        self._live_line = None

        self._build_ui()
        self._restore_last_state()

    def _restore_last_state(self):
        """Reopen with the indicator set + chart type from the last session."""
        from app.ui.chart_presets import load_last_state

        last = load_last_state()
        chart_type = last.get("chart_type")
        if chart_type in ("line", "candlestick"):
            self._chart_type = chart_type
            self.chart_type_toggle.set_active(chart_type, emit=False)
        indicators = last.get("indicators")
        if indicators:
            self.indicator_panel.set_state([dict(i) for i in indicators])

    def persist_state(self):
        """Save the current chart type / timeframe / active indicators so the
        detail view reopens as left. Called from the tab's shutdown()."""
        from app.ui.chart_presets import save_last_state
        try:
            save_last_state(self._chart_type, self._timeframe, self._active)
        except Exception:
            pass

    # ---- UI construction ------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        toolbar = QHBoxLayout()
        self.back_btn = QPushButton("← Back")
        self.back_btn.clicked.connect(self.backRequested.emit)
        toolbar.addWidget(self.back_btn)

        self.title_label = QLabel("—")
        self.title_label.setStyleSheet("font-size: 18px; font-weight: 700; background: transparent;")
        toolbar.addWidget(self.title_label)
        toolbar.addStretch()

        self.live_toggle = QPushButton("🔴 Live")
        self.live_toggle.setCheckable(True)
        self.live_toggle.setChecked(True)
        self.live_toggle.setObjectName("toggleBtn")
        self.live_toggle.setToolTip("Auto-refresh every few seconds -- intraday timeframes only")
        self.live_toggle.toggled.connect(self._on_live_toggled)
        toolbar.addWidget(self.live_toggle)

        self.indicators_btn = QPushButton("Indicators")
        self.indicators_btn.setCheckable(True)
        self.indicators_btn.setChecked(True)
        self.indicators_btn.setObjectName("toggleBtn")
        self.indicators_btn.setToolTip("Show or hide the indicator panel")
        self.indicators_btn.toggled.connect(self._on_indicators_btn)
        toolbar.addWidget(self.indicators_btn)

        self.chart_type_toggle = SegmentedToggle(
            [("line", "Line"), ("candlestick", "Candles")], active="candlestick")
        self.chart_type_toggle.toggled.connect(self._on_chart_type_toggled)
        toolbar.addWidget(self.chart_type_toggle)
        root.addLayout(toolbar)

        tf_row = QHBoxLayout()
        self._timeframe_group = QButtonGroup(self)
        self._timeframe_group.setExclusive(True)
        self._timeframe_buttons = {}
        for tf in TIMEFRAME_ORDER:
            btn = QPushButton(tf)
            btn.setObjectName("toggleBtn")
            btn.setCheckable(True)
            if tf == "5m":
                btn.setChecked(True)
            self._timeframe_group.addButton(btn)
            self._timeframe_buttons[tf] = btn
            tf_row.addWidget(btn)
        self._timeframe_group.buttonClicked.connect(self._on_timeframe_clicked)
        tf_row.addStretch()
        root.addLayout(tf_row)

        body = QHBoxLayout()
        body.setSpacing(10)

        center = QWidget()
        center_col = QVBoxLayout(center)
        center_col.setContentsMargins(0, 0, 0, 0)
        center_col.setSpacing(8)

        # The plot region swaps with a placeholder during load/error, so the
        # stats below stay put.
        self._chart_stack = QStackedWidget()
        self._placeholder = QLabel("")
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
        self._chart_stack.addWidget(self._placeholder)          # index 0

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground(theme.BG)
        self.glw.setMinimumHeight(360)
        self.glw.ci.setSpacing(6)
        self.glw.ci.setContentsMargins(4, 4, 4, 4)
        self.glw.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.glw.installEventFilter(self)
        self._chart_stack.addWidget(self.glw)                    # index 1
        center_col.addWidget(self._chart_stack, stretch=1)

        # Crosshair readout, overlaid top-left of the plot region.
        self._cross_label = QLabel(self.glw)
        self._cross_label.setStyleSheet(
            f"color: {theme.TEXT}; background: rgba(20,23,30,200); "
            f"border: 1px solid {theme.BORDER}; border-radius: 6px; padding: 4px 8px;")
        self._cross_label.setVisible(False)
        self._cross_label.move(64, 8)

        self.updated_label = QLabel("")
        self.updated_label.setStyleSheet(theme.hint_label_style())
        center_col.addWidget(self.updated_label)

        stats_grid = QGridLayout()
        stats_grid.setHorizontalSpacing(24)
        stats_grid.setVerticalSpacing(4)
        self._stats_value_labels = {}
        stat_fields = [
            ("open", "Open"), ("day_high", "High"), ("day_low", "Low"),
            ("prev_close", "Prev Close"), ("day_range", "Day Range"),
            ("week52_range", "52-Week Range"), ("volume", "Volume"),
            ("market_cap", "Market Cap"), ("pe", "P/E"),
        ]
        for i, (key, label_text) in enumerate(stat_fields):
            r, c = divmod(i, 3)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(theme.hint_label_style())
            val = QLabel("—")
            val.setStyleSheet("background: transparent;")
            pair = QHBoxLayout()
            pair.addWidget(lbl)
            pair.addWidget(val)
            pair.addStretch()
            container = QWidget()
            container.setLayout(pair)
            stats_grid.addWidget(container, r, c)
            self._stats_value_labels[key] = val
        center_col.addLayout(stats_grid)

        bidask_row = QHBoxLayout()
        bid_lbl = QLabel("Bid")
        bid_lbl.setStyleSheet(theme.hint_label_style())
        self._bid_value = QLabel("—")
        self._bid_value.setStyleSheet("background: transparent;")
        ask_lbl = QLabel("Ask")
        ask_lbl.setStyleSheet(theme.hint_label_style())
        self._ask_value = QLabel("—")
        self._ask_value.setStyleSheet("background: transparent;")
        bidask_row.addWidget(bid_lbl)
        bidask_row.addWidget(self._bid_value)
        bidask_row.addSpacing(16)
        bidask_row.addWidget(ask_lbl)
        bidask_row.addWidget(self._ask_value)
        bidask_row.addStretch()
        self._bidask_container = QWidget()
        self._bidask_container.setLayout(bidask_row)
        self._bidask_container.setVisible(False)
        center_col.addWidget(self._bidask_container)

        body.addWidget(center, stretch=1)

        self.indicator_panel = IndicatorPanel()
        self.indicator_panel.changed.connect(self._on_indicators_changed)
        self.indicator_panel.newCustomRequested.connect(self._on_new_custom)
        body.addWidget(self.indicator_panel)
        root.addLayout(body, stretch=1)

        self.set_loading()

    # ---- toolbar handlers -----------------------------------------------------

    def _on_indicators_btn(self, checked):
        self.indicator_panel.setVisible(checked)

    def _on_chart_type_toggled(self, chart_type):
        self._chart_type = chart_type
        self.chartTypeChanged.emit(chart_type)
        self._rebuild()

    def _on_timeframe_clicked(self, btn):
        self._timeframe = btn.text()
        self.timeframeChanged.emit(self._timeframe)

    def _on_live_toggled(self, checked):
        self.liveToggled.emit(checked)

    def _on_indicators_changed(self, instances):
        self._active = list(instances)
        self._rebuild()

    def _on_new_custom(self):
        from app.ui.chart_presets import save_custom_indicator
        from app.ui.custom_indicator_dialog import CustomIndicatorDialog

        dialog = CustomIndicatorDialog(sample_bars=self._bars, parent=self)
        if dialog.exec() != dialog.Accepted:
            return
        definition = dialog.definition()
        if not definition:
            return
        save_custom_indicator(definition)
        self.indicator_panel.reload()
        # Auto-enable the newly created indicator.
        active = self.indicator_panel.active_instances()
        active.append({"key": f"custom:{definition['name']}", "params": {}})
        self.indicator_panel.set_state(active)

    # ---- public API (unchanged for callers) -----------------------------------

    def set_symbol(self, symbol: str):
        self.title_label.setText(symbol)

    def set_timeframe_kind(self, kind: str):
        self._kind = kind
        intraday = kind == "intraday"
        self.live_toggle.setEnabled(intraday)
        self.live_toggle.setToolTip(
            "Auto-refresh every few seconds" if intraday
            else "Live updates apply to intraday timeframes")

    def active_indicators(self) -> list[dict]:
        return list(self._active)

    def set_active_indicators(self, instances: list[dict]):
        self.indicator_panel.set_state(instances)

    def set_loading(self):
        self._bars = None
        self._show_placeholder("Loading…")

    def set_error(self, message: str):
        self._bars = None
        symbol = self.title_label.text()
        self._show_placeholder(f"Couldn't load {symbol}: {message}")

    def set_data(self, chart_bars, key_stats):
        self._chart_bars = chart_bars
        self._key_stats = key_stats
        bars = getattr(chart_bars, "bars", None)
        self._display_window = getattr(chart_bars, "display_window", None)

        if bars is None or bars.empty:
            self._bars = None
            self._show_placeholder("No data")
            self._update_stats(key_stats, chart_bars)
            self._update_timestamp()
            return

        prev_bars = self._bars
        self._bars = bars
        self._update_stats(key_stats, chart_bars)
        self._update_timestamp()
        self._chart_stack.setCurrentIndex(1)

        if self._can_fast_update(prev_bars):
            self._apply_new_bars(bars)
        else:
            self._rebuild()

    # ---- placeholder ----------------------------------------------------------

    def _show_placeholder(self, text):
        self._placeholder.setText(text)
        self._chart_stack.setCurrentIndex(0)
        self._cross_label.setVisible(False)

    # ---- styling helpers ------------------------------------------------------

    def _style_plot(self, plot):
        vb = plot.getViewBox()
        vb.setBackgroundColor(theme.BG)
        plot.showAxis("right", False)
        plot.showAxis("top", False)
        for side in ("left", "bottom"):
            ax = plot.getAxis(side)
            ax.setPen(pg.mkPen(theme.BORDER))
            ax.setTextPen(pg.mkPen(theme.MUTED))
        plot.getAxis("left").setWidth(60)

    # ---- rebuild --------------------------------------------------------------

    def _compute_renders(self):
        """(instance, IndicatorRender) for each active indicator; bad ones skipped."""
        out = []
        for inst in self._active:
            spec = reg.get_indicator(inst["key"])
            if spec is None:
                continue
            try:
                render = spec.compute(self._bars, inst.get("params") or {})
            except Exception:
                continue
            out.append((inst, render))
        return out

    def _signature(self):
        """Identifies the current plot *structure* (chart type + active
        indicator instances). Unchanged between two set_data() calls means the
        existing pyqtgraph items can be updated in place (_apply_new_bars)
        instead of a full clear-and-redraw."""
        return (
            self._chart_type,
            tuple((i["key"], tuple(sorted((i.get("params") or {}).items()))) for i in self._active),
        )

    def _can_fast_update(self, prev_bars):
        return (
            prev_bars is not None
            and self._built_signature == self._signature()
            and self.price_plot is not None
            and self._price_item is not None
        )

    def _apply_new_bars(self, bars):
        """Update existing pyqtgraph items with fresh bar data -- no clear(),
        no flicker. Used for same-structure polls (the live-refresh path);
        _rebuild() still handles anything that changes the plot layout."""
        n_old = len(self._x) if self._x is not None else 0
        n = len(bars)
        x = np.arange(n)
        self._x = x

        opens = bars["Open"].to_numpy(dtype=float)
        highs = bars["High"].to_numpy(dtype=float)
        lows = bars["Low"].to_numpy(dtype=float)
        closes = bars["Close"].to_numpy(dtype=float)

        if self._chart_type == "line":
            self._price_item.setData(x, closes)
            try:
                self._price_item.setFillLevel(float(np.nanmin(lows)))
            except Exception:
                pass
        else:
            self._price_item.set_data({"open": opens, "high": highs, "low": lows, "close": closes})

        if self._volume_item is not None:
            volumes = np.nan_to_num(bars["Volume"].to_numpy(dtype=float))
            up = QColor(theme.BUY)
            up.setAlpha(150)
            down = QColor(theme.SELL)
            down.setAlpha(150)
            brushes = [up if closes[i] >= opens[i] else down for i in range(n)]
            self._volume_item.setOpts(x=x, height=volumes, brushes=brushes)

        renders = self._compute_renders()
        overlays = [r for _, r in renders if r.pane == "price"]
        own = [(inst, r) for inst, r in renders if r.pane == "own"]

        self._apply_series_update(self._overlay_items, overlays, x)
        for items, (inst, render) in zip(self._osc_items, own):
            self._apply_series_update([items], [render], x)

        self._update_live_line(closes)
        if self._time_axis is not None:
            self._time_axis.set_timestamps(list(bars.index))

        for p in self._all_plots:
            p.getViewBox().setLimits(xMin=-2, xMax=n + 1)

        # Auto-follow: if the user was viewing up to the previous latest bar,
        # keep the newest bar in frame; if they'd panned back to look at
        # history, leave their view alone.
        if n != n_old and self.price_plot is not None:
            x0, x1 = self.price_plot.getViewBox().viewRange()[0]
            following = x1 >= (n_old - 1.5)
            if following:
                shift = n - n_old
                self.price_plot.setXRange(x0 + shift, x1 + shift, padding=0)

    def _rebuild(self):
        if self._bars is None or self._bars.empty:
            return

        prev_x = None
        if self.price_plot is not None:
            try:
                prev_x = self.price_plot.getViewBox().viewRange()[0]
            except Exception:
                prev_x = None

        self.glw.clear()
        self._osc_plots = []
        self._vlines = []
        self._hline = None
        self._price_item = None
        self._volume_item = None
        self._live_line = None
        self._overlay_items = []
        self._osc_items = []

        bars = self._bars
        n = len(bars)
        x = np.arange(n)
        self._x = x

        renders = self._compute_renders()
        overlays = [r for _, r in renders if r.pane == "price"]
        own = [(inst, r) for inst, r in renders if r.pane == "own"]
        total = 2 + len(own)

        # Price pane.
        self.price_plot = self.glw.addPlot(row=0, col=0)
        self._style_plot(self.price_plot)
        self.price_plot.showGrid(x=False, y=True, alpha=0.12)
        self._draw_price(self.price_plot, bars, x)
        self._overlay_items = self._draw_series_group(self.price_plot, overlays, x)
        self._hide_bottom_axis(self.price_plot)
        pvb = self.price_plot.getViewBox()
        pvb.setAutoVisible(y=True)
        pvb.enableAutoRange(axis="y")

        # Volume pane.
        self.volume_plot = self.glw.addPlot(row=1, col=0)
        self._style_plot(self.volume_plot)
        self.volume_plot.setXLink(self.price_plot)
        self.volume_plot.setMaximumHeight(_VOLUME_PANE_H)
        self._draw_volume(self.volume_plot, bars, x)
        self.volume_plot.getViewBox().setAutoVisible(y=True)
        self.volume_plot.getViewBox().enableAutoRange(axis="y")

        plots = [self.price_plot, self.volume_plot]

        # Oscillator panes.
        for row_idx, (inst, render) in enumerate(own, start=2):
            p = self.glw.addPlot(row=row_idx, col=0)
            self._style_plot(p)
            p.setXLink(self.price_plot)
            p.setMaximumHeight(_OSC_PANE_H)
            self._osc_items.append(self._draw_osc(p, inst, render, x))
            self._osc_plots.append(p)
            plots.append(p)

        # Only the bottom pane shows time labels.
        for p in plots[:-1]:
            self._hide_bottom_axis(p)
        self._install_time_axis(plots[-1], bars)

        self._install_crosshair(plots, n)

        # Frame the display window (warm-up bars stay pan-reachable).
        if prev_x is not None:
            self.price_plot.setXRange(prev_x[0], prev_x[1], padding=0)
        else:
            self._frame_window(n)
        for p in plots:
            p.getViewBox().setLimits(xMin=-2, xMax=n + 1)

        self._all_plots = plots
        self._built_signature = self._signature()

    def _hide_bottom_axis(self, plot):
        ax = plot.getAxis("bottom")
        ax.setStyle(showValues=False)
        ax.setHeight(6)

    def _install_time_axis(self, plot, bars):
        axis = BarTimeAxis(orientation="bottom")
        axis.setPen(pg.mkPen(theme.BORDER))
        axis.setTextPen(pg.mkPen(theme.MUTED))
        axis.set_timestamps(list(bars.index))
        plot.setAxisItems({"bottom": axis})
        self._time_axis = axis

    # ---- drawing --------------------------------------------------------------

    def _draw_price(self, plot, bars, x):
        opens = bars["Open"].to_numpy(dtype=float)
        highs = bars["High"].to_numpy(dtype=float)
        lows = bars["Low"].to_numpy(dtype=float)
        closes = bars["Close"].to_numpy(dtype=float)

        if self._chart_type == "line":
            pen = pg.mkPen(theme.GREEN, width=2)
            fill = QColor(theme.GREEN)
            fill.setAlpha(40)
            base = float(np.nanmin(lows))
            item = pg.PlotDataItem(x, closes, pen=pen, connect="finite",
                                   fillLevel=base, brush=fill)
            plot.addItem(item)
            self._price_item = item
        else:
            item = CandlestickItem()
            item.set_data({"open": opens, "high": highs, "low": lows, "close": closes})
            plot.addItem(item)
            self._price_item = item

        # Dotted live-price line at the latest close, colored by the last tick.
        self._live_line = pg.InfiniteLine(angle=0, pen=pg.mkPen(theme.MUTED, style=Qt.DotLine))
        self._live_line.setZValue(15)
        plot.addItem(self._live_line, ignoreBounds=True)
        self._update_live_line(closes)

    def _update_live_line(self, closes):
        if self._live_line is None or len(closes) == 0:
            return
        last = closes[-1]
        if not np.isfinite(last):
            return
        prior = closes[-2] if len(closes) > 1 and np.isfinite(closes[-2]) else last
        color = theme.GREEN if last >= prior else theme.RED
        self._live_line.setPen(pg.mkPen(color, width=1, style=Qt.DotLine))
        self._live_line.setPos(float(last))

    def _draw_volume(self, plot, bars, x):
        volumes = np.nan_to_num(bars["Volume"].to_numpy(dtype=float))
        opens = bars["Open"].to_numpy(dtype=float)
        closes = bars["Close"].to_numpy(dtype=float)
        up = QColor(theme.BUY)
        up.setAlpha(150)
        down = QColor(theme.SELL)
        down.setAlpha(150)
        brushes = [up if closes[i] >= opens[i] else down for i in range(len(x))]
        bar = pg.BarGraphItem(x=x, height=volumes, width=0.7, brushes=brushes,
                              pen=pg.mkPen(None))
        plot.addItem(bar)
        plot.getAxis("left").setStyle(showValues=True)
        self._volume_item = bar

    def _draw_series_group(self, plot, renders, x):
        """Draw the PlotSeries of one or more renders on a price/overlay pane.
        Returns a list (parallel to `renders`) of item refs so a later data
        refresh can update values in place without redrawing (_apply_series_update)."""
        groups = []
        for render in renders:
            curves = {}
            others = []
            for s in render.series:
                if s.style == "histogram":
                    others.append(("hist", s.name, self._draw_histogram(plot, s, x)))
                    continue
                if s.style == "marker":
                    others.append(("marker", s.name, self._draw_markers(plot, s, x)))
                    continue
                pen = pg.mkPen(s.color, width=s.width)
                item = pg.PlotDataItem(x, s.values, pen=pen, connect="finite")
                plot.addItem(item)
                curves[s.name] = item
            # Band fills, once both edges exist. FillBetweenItem tracks its two
            # curves' data automatically, so it needs no explicit update later.
            for s in render.series:
                if s.fill_to and s.fill_to in curves and s.name in curves:
                    color = QColor(s.color)
                    color.setAlpha(30)
                    fill = pg.FillBetweenItem(curves[s.name], curves[s.fill_to], brush=color)
                    plot.addItem(fill)
            groups.append({"curves": curves, "others": others})
        return groups

    def _apply_series_update(self, groups, renders, x):
        for group, render in zip(groups, renders):
            curves = group["curves"]
            by_name = {s.name: s for s in render.series}
            for name, item in curves.items():
                s = by_name.get(name)
                if s is not None:
                    item.setData(x, s.values)
            for kind, name, item in group["others"]:
                s = by_name.get(name)
                if s is None or item is None:
                    continue
                if kind == "hist":
                    vals = np.asarray(s.values, dtype=float)
                    finite = np.nan_to_num(vals)
                    pos = QColor(theme.GREEN)
                    pos.setAlpha(140)
                    neg = QColor(theme.RED)
                    neg.setAlpha(140)
                    brushes = [pos if v >= 0 else neg for v in finite]
                    item.setOpts(x=x, height=finite, brushes=brushes)
                elif kind == "marker":
                    vals = np.asarray(s.values, dtype=float)
                    mask = np.isfinite(vals)
                    if mask.any():
                        item.setData(x[mask], vals[mask])
                    else:
                        item.setData([], [])

    def _draw_markers(self, plot, series, x):
        vals = np.asarray(series.values, dtype=float)
        mask = np.isfinite(vals)
        item = pg.ScatterPlotItem(size=8, symbol="t",
                                  brush=pg.mkBrush(series.color), pen=pg.mkPen(None))
        if mask.any():
            item.setData(x[mask], vals[mask])
        plot.addItem(item)
        return item

    def _draw_histogram(self, plot, series, x):
        vals = np.asarray(series.values, dtype=float)
        finite = np.nan_to_num(vals)
        pos = QColor(theme.GREEN)
        pos.setAlpha(140)
        neg = QColor(theme.RED)
        neg.setAlpha(140)
        brushes = [pos if v >= 0 else neg for v in finite]
        item = pg.BarGraphItem(x=x, height=finite, width=0.7,
                               brushes=brushes, pen=pg.mkPen(None))
        plot.addItem(item)
        return item

    def _draw_osc(self, plot, inst, render, x):
        group = self._draw_series_group(plot, [render], x)[0]
        for level, label in render.ref_levels:
            line = pg.InfiniteLine(pos=level, angle=0,
                                   pen=pg.mkPen(theme.BORDER, style=Qt.DashLine))
            plot.addItem(line)
        if render.y_range is not None:
            plot.getViewBox().setYRange(*render.y_range, padding=0.05)
            plot.getViewBox().setAutoVisible(y=False)
            plot.getViewBox().disableAutoRange(axis="y")
        else:
            plot.getViewBox().setAutoVisible(y=True)
            plot.getViewBox().enableAutoRange(axis="y")
        spec = reg.get_indicator(inst["key"])
        label = spec.instance_label(inst.get("params") or {}) if spec else inst["key"]
        text = pg.TextItem(label, color=theme.MUTED, anchor=(0, 0))
        text.setParentItem(plot.getViewBox())
        text.setPos(6, 4)
        return group

    def _frame_window(self, n):
        if self._display_window and self._display_window < n:
            self.price_plot.setXRange(n - self._display_window - 0.5, n - 0.5, padding=0.02)
        else:
            self.price_plot.setXRange(-0.5, n - 0.5, padding=0.02)

    # ---- crosshair ------------------------------------------------------------

    def _install_crosshair(self, plots, n):
        for p in plots:
            v = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.MUTED, style=Qt.DashLine))
            v.setZValue(20)
            v.hide()
            p.addItem(v, ignoreBounds=True)
            self._vlines.append(v)
        self._hline = pg.InfiniteLine(angle=0, pen=pg.mkPen(theme.MUTED, style=Qt.DashLine))
        self._hline.setZValue(20)
        self._hline.hide()
        self.price_plot.addItem(self._hline, ignoreBounds=True)

    def _on_mouse_moved(self, scene_pos):
        if self.price_plot is None or self._bars is None:
            return
        panes = self._all_plots
        hit = next((p for p in panes if p.sceneBoundingRect().contains(scene_pos)), None)
        if hit is None:
            self._hide_crosshair()
            return
        view_pt = hit.getViewBox().mapSceneToView(scene_pos)
        n = len(self._bars)
        idx = int(round(view_pt.x()))
        idx = max(0, min(n - 1, idx))
        for v in self._vlines:
            v.setPos(idx)
            v.show()
        if hit is self.price_plot:
            self._hline.setPos(view_pt.y())
            self._hline.show()
        else:
            self._hline.hide()
        self._update_cross_label(idx)

    def _hide_crosshair(self):
        for v in self._vlines:
            v.hide()
        if self._hline is not None:
            self._hline.hide()
        self._cross_label.setVisible(False)

    def _update_cross_label(self, idx):
        bars = self._bars
        if idx >= len(bars):
            return
        row = bars.iloc[idx]
        ts = bars.index[idx]
        try:
            ts_str = ts.strftime("%Y-%m-%d %H:%M") if hasattr(ts, "strftime") else str(ts)
            if self._kind == "intraday":
                ts_str += " PT"
        except Exception:
            ts_str = str(ts)
        vol_s = _fmt_vol(row.get("Volume"))
        self._cross_label.setText(
            f"{ts_str}   O {_fmt_price(row.get('Open'))}  H {_fmt_price(row.get('High'))}  "
            f"L {_fmt_price(row.get('Low'))}  C {_fmt_price(row.get('Close'))}  "
            f"V {vol_s if vol_s is not None else '—'}")
        self._cross_label.adjustSize()
        self._cross_label.setVisible(True)

    def eventFilter(self, obj, event):
        if obj is self.glw:
            if event.type() == QEvent.Leave:
                self._hide_crosshair()
            elif (event.type() == QEvent.NativeGesture
                  and event.gestureType() == Qt.ZoomNativeGesture
                  and self.price_plot is not None):
                factor = 1.0 / (1.0 + event.value())
                self.price_plot.getViewBox().scaleBy((factor, 1.0))
                return True
        return super().eventFilter(obj, event)

    # ---- stats ----------------------------------------------------------------

    def _update_stats(self, key_stats, chart_bars):
        ks = key_stats or {}

        def g(key):
            return ks.get(key) if ks else None

        self._stats_value_labels["open"].setText(_fmt_price(g("open")) if g("open") is not None else "—")
        self._stats_value_labels["day_high"].setText(_fmt_price(g("day_high")) if g("day_high") is not None else "—")
        self._stats_value_labels["day_low"].setText(_fmt_price(g("day_low")) if g("day_low") is not None else "—")
        prev_close = g("prev_close")
        if prev_close is None:
            prev_close = getattr(chart_bars, "prev_close", None)
        self._stats_value_labels["prev_close"].setText(_fmt_price(prev_close) if prev_close is not None else "—")

        day_low, day_high = g("day_low"), g("day_high")
        self._stats_value_labels["day_range"].setText(
            f"{_fmt_price(day_low)} – {_fmt_price(day_high)}"
            if day_low is not None and day_high is not None else "—")

        w_low, w_high = g("week52_low"), g("week52_high")
        self._stats_value_labels["week52_range"].setText(
            f"{_fmt_price(w_low)} – {_fmt_price(w_high)}"
            if w_low is not None and w_high is not None else "—")

        vol, avg_vol = g("volume"), g("avg_volume")
        vol_s, avg_s = _fmt_vol(vol), _fmt_vol(avg_vol)
        if vol_s is not None and avg_s is not None:
            self._stats_value_labels["volume"].setText(f"{vol_s} / avg {avg_s}")
        elif vol_s is not None:
            self._stats_value_labels["volume"].setText(vol_s)
        else:
            self._stats_value_labels["volume"].setText("—")

        mcap = g("market_cap")
        self._stats_value_labels["market_cap"].setText(_fmt_compact(mcap) if mcap is not None else "—")
        pe = g("pe")
        self._stats_value_labels["pe"].setText(f"{float(pe):.2f}" if pe is not None else "—")

        bid, ask = g("bid"), g("ask")
        if bid is None and ask is None:
            self._bidask_container.setVisible(False)
        else:
            self._bidask_container.setVisible(True)
            self._bid_value.setText(_fmt_price(bid) if bid is not None else "—")
            self._ask_value.setText(_fmt_price(ask) if ask is not None else "—")

    def _update_timestamp(self):
        now = datetime.datetime.now().strftime("%H:%M:%S")
        self.updated_label.setText(f"Last updated {now}")
