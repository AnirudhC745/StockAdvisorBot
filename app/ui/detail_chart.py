import datetime

import numpy as np
import pandas as pd
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.ui import theme
from app.ui.segmented_toggle import SegmentedToggle

TIMEFRAME_ORDER = ["1m", "5m", "15m", "1h", "1D", "1W", "1M", "3M", "1Y", "5Y"]

EMA9_COLOR = "#60a5fa"
EMA21_COLOR = "#c084fc"
SMA50_COLOR = "#60a5fa"
SMA200_COLOR = "#c084fc"

_SIDE_MARGIN = 50
_TOP_MARGIN = 14
_BOTTOM_MARGIN = 26
_MIN_VISIBLE_BARS = 10
# Trackpad pinch fires many more update events per gesture than a mouse wheel
# ever does, so its raw scale delta is damped before being turned into a zoom
# factor -- otherwise a single pinch zooms far past where fingers stopped.
_PINCH_SENSITIVITY = 0.4


def _fmt_compact(n):
    if n is None:
        return "—"
    n = float(n)
    sign = "-" if n < 0 else ""
    n = abs(n)
    if n >= 1e12:
        return f"{sign}${n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{sign}${n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{sign}${n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{sign}${n / 1e3:.1f}K"
    return f"{sign}${n:.2f}"


def _fmt_vol(n):
    if n is None:
        return None
    n = float(n)
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{n:.0f}"


def _fmt_price(v):
    if v is None:
        return "—"
    return f"{float(v):,.2f}"


def _fmt_axis_ts(ts, span):
    # Format granularity tracks the visible span, not the fetch timeframe, so
    # zooming into a small window of a long daily/weekly chart naturally
    # reveals day-level (or even time-of-day) labels instead of staying stuck
    # at "Jan '24" the whole way in.
    try:
        if span < datetime.timedelta(days=1):
            return ts.strftime("%-I:%M %p")
        if span < datetime.timedelta(days=300):
            return ts.strftime("%b %-d")
        return ts.strftime("%b '%y")
    except Exception:
        return str(ts)


class _PlaceholderMixin:
    def _set_placeholder(self, text):
        self._placeholder = text
        self.update()

    def _paint_placeholder(self, painter, rect):
        painter.setPen(QColor(theme.MUTED))
        f = QFont()
        f.setPointSize(12)
        painter.setFont(f)
        painter.drawText(rect, Qt.AlignCenter, self._placeholder)


class _PriceCanvas(_PlaceholderMixin, QWidget):
    def __init__(self, owner, parent=None):
        super().__init__(parent)
        self._owner = owner
        self._placeholder = ""
        self.setMinimumHeight(280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()

        if self._placeholder:
            self._paint_placeholder(painter, rect)
            painter.end()
            return

        owner = self._owner
        bars = owner._windowed_bars()
        if bars is None or bars.empty:
            self._paint_placeholder(painter, rect)
            painter.end()
            return

        layout = owner._layout_bars(self.width(), self.height())
        if layout is None:
            painter.end()
            return

        x_centers, bar_w, y_of, lo, hi, top, bottom = layout

        painter.setPen(QPen(QColor(theme.BORDER), 1))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = top + frac * (bottom - top)
            painter.drawLine(QPointF(_SIDE_MARGIN, y), QPointF(self.width() - _SIDE_MARGIN, y))

        painter.setPen(QColor(theme.MUTED))
        f = QFont()
        f.setPointSize(9)
        painter.setFont(f)
        for frac in (0.0, 0.5, 1.0):
            val = hi - frac * (hi - lo)
            y = top + frac * (bottom - top)
            painter.drawText(
                QPointF(4, y + 4),
                _fmt_price(val),
            )

        closes = bars["Close"].to_numpy(dtype=float)
        opens = bars["Open"].to_numpy(dtype=float)
        highs = bars["High"].to_numpy(dtype=float)
        lows = bars["Low"].to_numpy(dtype=float)

        if owner._chart_type == "line":
            path = QPainterPath()
            for i, x in enumerate(x_centers):
                y = y_of(closes[i])
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)

            fill_path = QPainterPath(path)
            fill_path.lineTo(x_centers[-1], bottom)
            fill_path.lineTo(x_centers[0], bottom)
            fill_path.closeSubpath()
            grad = QLinearGradient(0, top, 0, bottom)
            grad.setColorAt(0.0, QColor(theme.GREEN_TINT))
            grad.setColorAt(1.0, QColor(0, 0, 0, 0))
            painter.fillPath(fill_path, QBrush(grad))

            painter.setPen(QPen(QColor(theme.GREEN), 2))
            painter.drawPath(path)
        else:
            for i, x in enumerate(x_centers):
                o, h, l, c = opens[i], highs[i], lows[i], closes[i]
                up = c >= o
                color = QColor(theme.BUY if up else theme.SELL)
                painter.setPen(QPen(color, 1))
                painter.drawLine(QPointF(x, y_of(h)), QPointF(x, y_of(l)))
                body_top = y_of(max(o, c))
                body_bottom = y_of(min(o, c))
                if body_bottom - body_top < 1:
                    body_bottom = body_top + 1
                painter.setBrush(QBrush(color))
                painter.drawRect(
                    x - bar_w / 2.0, body_top, bar_w, body_bottom - body_top
                )

        legend_x = _SIDE_MARGIN
        legend_y = 12
        f2 = QFont()
        f2.setPointSize(9)
        f2.setBold(True)
        painter.setFont(f2)

        def draw_legend(text, color):
            nonlocal legend_x
            painter.setPen(QColor(color))
            painter.drawText(QPointF(legend_x, legend_y), text)
            legend_x += 10 + painter.fontMetrics().horizontalAdvance(text)

        overlays = owner._active_overlays()
        for name, series in overlays:
            color = owner._overlay_color(name)
            path = QPainterPath()
            started = False
            for i, x in enumerate(x_centers):
                val = series[i] if i < len(series) else np.nan
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    started = False
                    continue
                y = y_of(val)
                if not started:
                    path.moveTo(x, y)
                    started = True
                else:
                    path.lineTo(x, y)
            painter.setPen(QPen(QColor(color), 1.5))
            painter.drawPath(path)
            draw_legend(owner._overlay_label(name), color)

        cross = owner._crosshair_x
        if cross is not None:
            idx = owner._nearest_bar_index(cross)
            if idx is not None:
                x = x_centers[idx]
                pen = QPen(QColor(theme.MUTED), 1, Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(QPointF(x, top), QPointF(x, bottom))
                if owner._crosshair_y is not None:
                    painter.drawLine(
                        QPointF(_SIDE_MARGIN, owner._crosshair_y),
                        QPointF(self.width() - _SIDE_MARGIN, owner._crosshair_y),
                    )
                owner._paint_crosshair_label(painter, self, idx, x, owner._crosshair_y)

        painter.end()

    def mouseMoveEvent(self, event):
        if self._owner._dragging:
            self._owner._on_drag_move(event.position().x())
        else:
            self._owner._on_price_mouse_move(event.position().x(), event.position().y())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._owner._on_drag_start(event.position().x())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._owner._on_drag_end()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._owner._reset_zoom()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        self._owner._on_wheel(event, self.width())
        event.accept()

    def event(self, event):
        if event.type() == QEvent.NativeGesture and event.gestureType() == Qt.ZoomNativeGesture:
            self._owner._on_pinch_zoom(event.value(), event.position().x(), self.width())
            return True
        return super().event(event)

    def leaveEvent(self, event):
        self._owner._on_leave()

    def resizeEvent(self, event):
        self._owner._invalidate_layout()
        super().resizeEvent(event)


class _VolumeCanvas(_PlaceholderMixin, QWidget):
    def __init__(self, owner, parent=None):
        super().__init__(parent)
        self._owner = owner
        self._placeholder = ""
        self.setMinimumHeight(70)
        self.setMaximumHeight(90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()

        if self._placeholder:
            self._paint_placeholder(painter, rect)
            painter.end()
            return

        owner = self._owner
        bars = owner._windowed_bars()
        if bars is None or bars.empty:
            painter.end()
            return

        layout = owner._layout_bars(self.width(), self.height())
        if layout is None:
            painter.end()
            return

        x_centers, bar_w, _y_of, _lo, _hi, top, bottom = layout

        volumes = bars["Volume"].to_numpy(dtype=float)
        opens = bars["Open"].to_numpy(dtype=float)
        closes = bars["Close"].to_numpy(dtype=float)
        max_vol = float(np.nanmax(volumes)) if len(volumes) else 0.0
        if max_vol <= 0:
            max_vol = 1.0

        for i, x in enumerate(x_centers):
            v = volumes[i] if not np.isnan(volumes[i]) else 0.0
            h = (v / max_vol) * (bottom - top)
            color = QColor(theme.BUY if closes[i] >= opens[i] else theme.SELL)
            painter.setBrush(QBrush(color))
            painter.setPen(Qt.NoPen)
            painter.drawRect(x - bar_w / 2.0, bottom - h, bar_w, h)

        owner._paint_time_axis(painter, x_centers, bars, bottom)

        cross = owner._crosshair_x
        if cross is not None:
            idx = owner._nearest_bar_index(cross)
            if idx is not None:
                x = x_centers[idx]
                pen = QPen(QColor(theme.MUTED), 1, Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(QPointF(x, 0), QPointF(x, self.height()))

        painter.end()

    def mouseMoveEvent(self, event):
        if self._owner._dragging:
            self._owner._on_drag_move(event.position().x())
        else:
            self._owner._on_volume_mouse_move(event.position().x())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._owner._on_drag_start(event.position().x())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._owner._on_drag_end()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._owner._reset_zoom()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        self._owner._on_wheel(event, self.width())
        event.accept()

    def event(self, event):
        if event.type() == QEvent.NativeGesture and event.gestureType() == Qt.ZoomNativeGesture:
            self._owner._on_pinch_zoom(event.value(), event.position().x(), self.width())
            return True
        return super().event(event)

    def leaveEvent(self, event):
        self._owner._on_leave()

    def resizeEvent(self, event):
        self._owner._invalidate_layout()
        super().resizeEvent(event)


class DetailChartWidget(QWidget):
    backRequested = Signal()
    chartTypeChanged = Signal(str)
    timeframeChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bars = None
        self._key_stats = None
        self._kind = "intraday"
        self._chart_type = "candlestick"
        self._timeframe = "5m"
        self._overlay_series = {}
        self._crosshair_x = None
        self._crosshair_y = None
        self._layout_cache = None
        self._layout_cache_key = None
        # None/None means "show the full fetched range" -- otherwise these are
        # bar-index bounds into self._bars defining the zoomed/panned window.
        self._view_start = None
        self._view_end = None
        self._dragging = False
        self._drag_start_x = None
        self._drag_start_view = None
        # Mouse mode (default): wheel notches zoom in/out.
        # Trackpad mode: pinch (delivered by Qt as a Ctrl-modified wheel event
        # on macOS) zooms, plain two-finger swipe pans left/right.
        self._trackpad_mode = False
        self._build_ui()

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

        self.trackpad_btn = QPushButton("Trackpad")
        self.trackpad_btn.setProperty("subtle", True)
        self.trackpad_btn.setCheckable(True)
        self.trackpad_btn.setToolTip(
            "Optimize chart gestures for a trackpad: pinch to zoom, "
            "two-finger swipe to pan. Off = mouse wheel zooms."
        )
        self.trackpad_btn.clicked.connect(self._on_trackpad_toggled)
        toolbar.addWidget(self.trackpad_btn)

        self.chart_type_toggle = SegmentedToggle(
            [("line", "Line"), ("candlestick", "Candles")], active="candlestick"
        )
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

        overlay_row = QHBoxLayout()
        self.vwap_cb = QCheckBox("VWAP")
        self.ema9_cb = QCheckBox("EMA 9")
        self.ema21_cb = QCheckBox("EMA 21")
        self.sma50_cb = QCheckBox("SMA 50")
        self.sma200_cb = QCheckBox("SMA 200")
        for cb in (self.vwap_cb, self.ema9_cb, self.ema21_cb, self.sma50_cb, self.sma200_cb):
            cb.setChecked(False)
            cb.stateChanged.connect(self._on_overlay_state_changed)
            overlay_row.addWidget(cb)
        overlay_row.addStretch()
        root.addLayout(overlay_row)
        self._apply_kind_visibility()

        # Everything below the toolbar/timeframe/overlay controls scrolls as a
        # unit, so the chart always renders at its full minimum height (and
        # candles/wicks are never squeezed or clipped) on short windows --
        # the info row below just scrolls into view instead.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)

        self.price_canvas = _PriceCanvas(self)
        content_layout.addWidget(self.price_canvas, stretch=4)

        self.volume_canvas = _VolumeCanvas(self)
        content_layout.addWidget(self.volume_canvas, stretch=1)

        self.updated_label = QLabel("")
        self.updated_label.setStyleSheet(theme.hint_label_style())
        content_layout.addWidget(self.updated_label)

        stats_grid = QGridLayout()
        stats_grid.setHorizontalSpacing(24)
        stats_grid.setVerticalSpacing(4)
        self._stats_value_labels = {}
        stat_fields = [
            ("open", "Open"),
            ("day_high", "High"),
            ("day_low", "Low"),
            ("prev_close", "Prev Close"),
            ("day_range", "Day Range"),
            ("week52_range", "52-Week Range"),
            ("volume", "Volume"),
            ("market_cap", "Market Cap"),
            ("pe", "P/E"),
        ]
        for i, (key, label_text) in enumerate(stat_fields):
            row, col = divmod(i, 3)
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
            stats_grid.addWidget(container, row, col)
            self._stats_value_labels[key] = val
        content_layout.addLayout(stats_grid)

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
        content_layout.addWidget(self._bidask_container)
        self._bidask_container.setVisible(False)

        scroll.setWidget(content)
        root.addWidget(scroll, stretch=1)

        self.set_loading()

    def _apply_kind_visibility(self):
        intraday = self._kind == "intraday"
        self.vwap_cb.setVisible(intraday)
        self.ema9_cb.setVisible(intraday)
        self.ema21_cb.setVisible(intraday)
        self.sma50_cb.setVisible(not intraday)
        self.sma200_cb.setVisible(not intraday)

    def _on_chart_type_toggled(self, chart_type):
        self._chart_type = chart_type
        self.chartTypeChanged.emit(self._chart_type)
        self._invalidate_layout()
        self.price_canvas.update()

    def _on_timeframe_clicked(self, btn):
        tf = btn.text()
        self._timeframe = tf
        self.timeframeChanged.emit(tf)

    def _on_trackpad_toggled(self):
        self._trackpad_mode = self.trackpad_btn.isChecked()

    def _on_overlay_state_changed(self, _state):
        self._invalidate_layout()
        self.price_canvas.update()

    def set_symbol(self, symbol: str):
        self.title_label.setText(symbol)
        self._reset_zoom()

    def set_timeframe_kind(self, kind: str):
        self._kind = kind
        self._apply_kind_visibility()
        self._reset_zoom()

    def set_loading(self):
        self._bars = None
        self._key_stats = None
        self._overlay_series = {}
        self.price_canvas._set_placeholder("Loading…")
        self.volume_canvas._set_placeholder("Loading…")
        self._invalidate_layout()

    def set_error(self, message: str):
        self._bars = None
        self._key_stats = None
        self._overlay_series = {}
        symbol = self.title_label.text()
        self.price_canvas._set_placeholder(f"Couldn't load {symbol}: {message}")
        self.volume_canvas._set_placeholder("")
        self._invalidate_layout()

    def set_data(self, chart_bars, key_stats):
        self._chart_bars_obj = chart_bars
        bars = getattr(chart_bars, "bars", None)
        self._key_stats = key_stats

        if bars is None or bars.empty:
            self._bars = None
            self._overlay_series = {}
            self.price_canvas._set_placeholder("No data")
            self.volume_canvas._set_placeholder("No data")
            self._update_stats(key_stats, chart_bars)
            self._update_timestamp()
            self._invalidate_layout()
            return

        self._bars = bars
        self.price_canvas._set_placeholder("")
        self.volume_canvas._set_placeholder("")
        self._recompute_overlays()
        self._update_stats(key_stats, chart_bars)
        self._update_timestamp()
        self._invalidate_layout()
        self.price_canvas.update()
        self.volume_canvas.update()

    def toggle_overlay(self, name: str, enabled: bool):
        mapping = {
            "vwap": self.vwap_cb,
            "ema9": self.ema9_cb,
            "ema21": self.ema21_cb,
            "sma50": self.sma50_cb,
            "sma200": self.sma200_cb,
        }
        cb = mapping.get(name)
        if cb is not None:
            cb.setChecked(enabled)

    def _recompute_overlays(self):
        bars = self._bars
        series = {}
        if bars is None or bars.empty:
            self._overlay_series = series
            return
        high = bars["High"]
        low = bars["Low"]
        close = bars["Close"]
        volume = bars["Volume"]

        if self._kind == "intraday":
            typical = (high + low + close) / 3.0
            cum_tp_vol = (typical * volume).cumsum()
            cum_vol = volume.cumsum().replace(0, np.nan)
            vwap = cum_tp_vol / cum_vol
            series["vwap"] = vwap.to_numpy(dtype=float)
            series["ema9"] = close.ewm(span=9, adjust=False).mean().to_numpy(dtype=float)
            series["ema21"] = close.ewm(span=21, adjust=False).mean().to_numpy(dtype=float)
        else:
            series["sma50"] = close.rolling(window=50).mean().to_numpy(dtype=float)
            series["sma200"] = close.rolling(window=200).mean().to_numpy(dtype=float)

        self._overlay_series = series

    def _active_overlays(self):
        start, end = self._view_range()
        result = []
        if self._kind == "intraday":
            if self.vwap_cb.isChecked() and "vwap" in self._overlay_series:
                result.append(("vwap", self._overlay_series["vwap"][start:end]))
            if self.ema9_cb.isChecked() and "ema9" in self._overlay_series:
                result.append(("ema9", self._overlay_series["ema9"][start:end]))
            if self.ema21_cb.isChecked() and "ema21" in self._overlay_series:
                result.append(("ema21", self._overlay_series["ema21"][start:end]))
        else:
            if self.sma50_cb.isChecked() and "sma50" in self._overlay_series:
                result.append(("sma50", self._overlay_series["sma50"][start:end]))
            if self.sma200_cb.isChecked() and "sma200" in self._overlay_series:
                result.append(("sma200", self._overlay_series["sma200"][start:end]))
        return result

    def _overlay_color(self, name):
        return {
            "vwap": theme.ACCENT,
            "ema9": EMA9_COLOR,
            "ema21": EMA21_COLOR,
            "sma50": SMA50_COLOR,
            "sma200": SMA200_COLOR,
        }.get(name, theme.TEXT)

    def _overlay_label(self, name):
        return {
            "vwap": "VWAP",
            "ema9": "EMA 9",
            "ema21": "EMA 21",
            "sma50": "SMA 50",
            "sma200": "SMA 200",
        }.get(name, name)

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
        if day_low is not None and day_high is not None:
            self._stats_value_labels["day_range"].setText(f"{_fmt_price(day_low)} – {_fmt_price(day_high)}")
        else:
            self._stats_value_labels["day_range"].setText("—")

        w_low, w_high = g("week52_low"), g("week52_high")
        if w_low is not None and w_high is not None:
            self._stats_value_labels["week52_range"].setText(f"{_fmt_price(w_low)} – {_fmt_price(w_high)}")
        else:
            self._stats_value_labels["week52_range"].setText("—")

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

    def _invalidate_layout(self):
        self._layout_cache = None
        self._layout_cache_key = None

    # --- zoom / pan ------------------------------------------------------------

    def _view_range(self):
        if self._bars is None:
            return 0, 0
        n = len(self._bars)
        start = self._view_start if self._view_start is not None else 0
        end = self._view_end if self._view_end is not None else n
        start = max(0, min(int(round(start)), n))
        end = max(start + 1, min(int(round(end)), n))
        return start, end

    def _raw_view_range(self):
        # Unrounded view bounds, used by the incremental zoom/pan handlers so
        # fractional deltas from a rapid trackpad gesture accumulate across
        # calls instead of being quantized away by rounding on every event.
        if self._bars is None:
            return 0.0, 0.0
        n = len(self._bars)
        start = self._view_start if self._view_start is not None else 0.0
        end = self._view_end if self._view_end is not None else float(n)
        return float(start), float(end)

    def _windowed_bars(self):
        if self._bars is None:
            return None
        start, end = self._view_range()
        return self._bars.iloc[start:end]

    def _reset_zoom(self):
        self._view_start = None
        self._view_end = None
        self._invalidate_layout()
        self.price_canvas.update()
        self.volume_canvas.update()

    def _on_wheel(self, event, canvas_width):
        if self._bars is None or self._bars.empty:
            return
        cursor_x = event.position().x()

        if not self._trackpad_mode:
            self._on_wheel_zoom(event.angleDelta().y(), cursor_x, canvas_width)
            return

        # Trackpad mode: real pinch-to-zoom arrives separately as a
        # QNativeGestureEvent (see _PriceCanvas/_VolumeCanvas.event()), so any
        # plain wheel event here is a two-finger swipe -- pan, don't zoom.
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()
        dx = pixel_delta.x() if not pixel_delta.isNull() else angle_delta.x() / 8.0
        if dx:
            self._on_trackpad_pan(dx, canvas_width)

    def _on_trackpad_pan(self, dx, canvas_width):
        if self._bars is None or self._bars.empty:
            return
        start, end = self._raw_view_range()
        visible = end - start
        usable = max(canvas_width - 2 * _SIDE_MARGIN, 1)
        # Same "content follows the gesture" convention as click-drag panning.
        bar_delta = -dx / usable * visible

        n_total = len(self._bars)
        new_start = start + bar_delta
        new_end = end + bar_delta
        if new_start < 0:
            new_end -= new_start
            new_start = 0
        if new_end > n_total:
            new_start -= new_end - n_total
            new_end = n_total
        new_start = max(0, new_start)

        self._view_start = new_start
        self._view_end = new_start + visible
        self._invalidate_layout()
        self.price_canvas.update()
        self.volume_canvas.update()

    def _on_wheel_zoom(self, delta_y, cursor_x, canvas_width):
        if self._bars is None or self._bars.empty or not delta_y:
            return
        factor = 0.85 if delta_y > 0 else 1 / 0.85
        self._zoom_by_factor(factor, cursor_x, canvas_width)

    def _on_pinch_zoom(self, value, cursor_x, canvas_width):
        if self._bars is None or self._bars.empty or not value:
            return
        # `value` is the OS-reported fractional scale change for this single
        # gesture update (small, e.g. ~0.01-0.05) -- damped and converted
        # directly into a zoom factor so speed tracks actual finger movement
        # rather than the much higher pinch event rate.
        value = max(-0.9, min(0.9, value)) * _PINCH_SENSITIVITY
        factor = 1.0 / (1.0 + value)
        self._zoom_by_factor(factor, cursor_x, canvas_width)

    def _zoom_by_factor(self, factor, cursor_x, canvas_width):
        n_total = len(self._bars)
        start, end = self._raw_view_range()
        visible = end - start

        # anchor the bar under the cursor so zooming keeps pointing at the
        # same spot instead of always re-centering on the window's midpoint
        frac = 0.5
        usable = canvas_width - 2 * _SIDE_MARGIN
        if usable > 0:
            frac = min(max((cursor_x - _SIDE_MARGIN) / usable, 0.0), 1.0)
        anchor = start + frac * visible

        min_visible = min(_MIN_VISIBLE_BARS, n_total)
        new_visible = max(min_visible, min(visible * factor, n_total))

        new_start = anchor - frac * new_visible
        new_end = new_start + new_visible
        if new_start < 0:
            new_end -= new_start
            new_start = 0
        if new_end > n_total:
            new_start -= new_end - n_total
            new_end = n_total
        new_start = max(0, new_start)

        self._view_start = new_start
        self._view_end = new_start + new_visible
        self._invalidate_layout()
        self.price_canvas.update()
        self.volume_canvas.update()

    def _on_drag_start(self, x):
        if self._bars is None or self._bars.empty:
            return
        self._dragging = True
        self._drag_start_x = x
        self._drag_start_view = self._view_range()
        self.price_canvas.setCursor(Qt.ClosedHandCursor)

    def _on_drag_move(self, x):
        if not self._dragging or self._bars is None or self._bars.empty:
            return
        start, end = self._drag_start_view
        visible = end - start
        usable = max(self.price_canvas.width() - 2 * _SIDE_MARGIN, 1)
        bar_delta = -(x - self._drag_start_x) / usable * visible

        n_total = len(self._bars)
        new_start = start + bar_delta
        new_end = end + bar_delta
        if new_start < 0:
            new_end -= new_start
            new_start = 0
        if new_end > n_total:
            new_start -= new_end - n_total
            new_end = n_total
        new_start = max(0, new_start)

        self._view_start = int(round(new_start))
        self._view_end = int(round(new_start + visible))
        self._invalidate_layout()
        self.price_canvas.update()
        self.volume_canvas.update()

    def _on_drag_end(self):
        self._dragging = False
        self._drag_start_view = None
        self.price_canvas.setCursor(Qt.ArrowCursor)

    def _paint_time_axis(self, painter, x_centers, bars, axis_top):
        if bars is None or bars.empty or not x_centers:
            return
        n = len(bars)
        max_labels = 6
        step = max(1, n // max_labels)
        indices = list(range(0, n, step))
        if indices[-1] != n - 1:
            indices.append(n - 1)

        span = (bars.index[-1] - bars.index[0]) if n > 1 else datetime.timedelta(0)

        f = QFont()
        f.setPointSize(9)
        painter.setFont(f)
        fm = painter.fontMetrics()
        tick_pen = QPen(QColor(theme.BORDER), 1)

        last_right = -1e9
        for i in indices:
            label = _fmt_axis_ts(bars.index[i], span)
            x = x_centers[i]
            text_w = fm.horizontalAdvance(label)
            text_x = x - text_w / 2.0
            if text_x < last_right + 6:
                continue
            painter.setPen(tick_pen)
            painter.drawLine(QPointF(x, axis_top), QPointF(x, axis_top + 4))
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(QPointF(text_x, axis_top + 4 + fm.ascent()), label)
            last_right = text_x + text_w

    def _layout_bars(self, width, height):
        bars = self._windowed_bars()
        if bars is None or bars.empty:
            return None

        start, end = self._view_range()
        n = len(bars)
        cache_key = (width, height, start, end)
        if self._layout_cache_key == cache_key and self._layout_cache is not None:
            return self._layout_cache

        top = _TOP_MARGIN
        bottom = height - _BOTTOM_MARGIN
        usable_w = max(width - 2 * _SIDE_MARGIN, 1)

        if n == 1:
            x_centers = [width / 2.0]
            bar_w = min(usable_w * 0.5, 20)
        else:
            step = usable_w / n
            x_centers = [_SIDE_MARGIN + step * (i + 0.5) for i in range(n)]
            bar_w = max(min(step * 0.6, 20), 1)

        highs = bars["High"].to_numpy(dtype=float)
        lows = bars["Low"].to_numpy(dtype=float)
        vals = [v for v in np.concatenate([highs, lows]) if not np.isnan(v)]

        for series in self._overlay_series.values():
            for v in series[start:end]:
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    vals.append(float(v))

        if not vals:
            lo, hi = 0.0, 1.0
        else:
            lo, hi = min(vals), max(vals)
            if lo == hi:
                lo -= 1.0
                hi += 1.0
            else:
                pad = (hi - lo) * 0.08
                lo -= pad
                hi += pad

        span = (hi - lo) or 1.0

        def y_of(v):
            return bottom - (v - lo) / span * (bottom - top)

        self._layout_cache = (x_centers, bar_w, y_of, lo, hi, top, bottom)
        self._layout_cache_key = cache_key
        # x-position bookkeeping shared with crosshair handling
        self._bar_x_centers = x_centers
        self._bar_width = bar_w
        return self._layout_cache

    def _nearest_bar_index(self, x):
        centers = getattr(self, "_bar_x_centers", None)
        if not centers:
            return None
        best_i, best_d = None, None
        for i, cx in enumerate(centers):
            d = abs(cx - x)
            if best_d is None or d < best_d:
                best_d, best_i = d, i
        return best_i

    def _on_price_mouse_move(self, x, y):
        if self._bars is None or self._bars.empty:
            return
        self._crosshair_x = x
        self._crosshair_y = y
        self.price_canvas.update()
        self.volume_canvas.update()

    def _on_volume_mouse_move(self, x):
        if self._bars is None or self._bars.empty:
            return
        self._crosshair_x = x
        self._crosshair_y = None
        self.price_canvas.update()
        self.volume_canvas.update()

    def _on_leave(self):
        self._crosshair_x = None
        self._crosshair_y = None
        self.price_canvas.update()
        self.volume_canvas.update()

    def _paint_crosshair_label(self, painter, canvas_widget, idx, x, y):
        bars = self._windowed_bars()
        if bars is None or idx is None or idx >= len(bars):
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
        lines = [
            ts_str,
            f"O {_fmt_price(row.get('Open'))}  H {_fmt_price(row.get('High'))}",
            f"L {_fmt_price(row.get('Low'))}  C {_fmt_price(row.get('Close'))}",
            f"V {vol_s if vol_s is not None else '—'}",
        ]

        f = QFont()
        f.setPointSize(9)
        painter.setFont(f)
        fm = painter.fontMetrics()
        text_w = max(fm.horizontalAdvance(line) for line in lines) + 16
        text_h = fm.height() * len(lines) + 10

        label_y = y if y is not None else _TOP_MARGIN
        box_x = x + 12
        box_y = label_y - text_h / 2.0
        if box_x + text_w > canvas_widget.width() - 4:
            box_x = x - 12 - text_w
        box_y = max(4, min(box_y, canvas_widget.height() - text_h - 4))

        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(QBrush(QColor(theme.SURFACE_2)))
        painter.drawRoundedRect(box_x, box_y, text_w, text_h, 6, 6)

        painter.setPen(QColor(theme.TEXT))
        ty = box_y + fm.ascent() + 5
        for line in lines:
            painter.drawText(QPointF(box_x + 8, ty), line)
            ty += fm.height()
