"""Side-by-side comparison of two stocks.

Overlays both price series on one chart, normalized to percent change from the
start of the window (the only fair way to draw a $900 stock against a $20 one),
plus a head-to-head table of key stats with the better value highlighted.

Fetching runs on its own QThread (same defensive pattern as ChartRefreshThread):
a generation counter invalidates in-flight results whenever the user changes a
symbol or timeframe, so stale responses never land on the wrong view.
"""

import threading

import pandas as pd

from PySide6.QtCore import QEvent, QPointF, QRectF, QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.chart_data import DEFAULT_TIMEFRAME, TIMEFRAME_ORDER, fetch_bars, fetch_key_stats
from app.ui import theme
from app.ui.segmented_toggle import SegmentedToggle

# Series colors: A keeps the brand green; B gets amber for maximum contrast
# against both the green and the red/green change labels.
COLOR_A = theme.GREEN
COLOR_B = "#f59e0b"

_COMPARE_DEFAULT_TIMEFRAME = "1M"  # comparisons read best over weeks, not minutes

_MIN_VISIBLE_BARS = 10
# Trackpad pinch fires many more update events per gesture than a mouse wheel
# ever does, so its raw scale delta is damped before being turned into a zoom
# factor -- otherwise a single pinch zooms far past where fingers stopped.
_PINCH_SENSITIVITY = 0.4


class CompareFetchThread(QThread):
    """Fetches bars + stats for both symbols off the UI thread."""

    ready = Signal(int, object, object, object, object)  # gen, bars_a, bars_b, stats_a, stats_b
    failed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._request = None  # (generation, symbol_a, symbol_b, timeframe)

    def request(self, generation, symbol_a, symbol_b, timeframe):
        with self._lock:
            self._request = (generation, symbol_a, symbol_b, timeframe)
        self._wake.set()

    def stop(self):
        self._stop.set()
        self._wake.set()

    def _current_generation(self):
        with self._lock:
            return self._request[0] if self._request else -1

    def run(self):
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                return
            with self._lock:
                req = self._request
            if req is None:
                continue
            generation, sym_a, sym_b, timeframe = req

            bars_a = fetch_bars(sym_a, timeframe)
            if self._stop.is_set() or self._current_generation() != generation:
                continue
            bars_b = fetch_bars(sym_b, timeframe)
            if self._stop.is_set() or self._current_generation() != generation:
                continue

            missing = [s for s, b in ((sym_a, bars_a), (sym_b, bars_b)) if b is None]
            if missing:
                self.failed.emit(generation, f"No data for {', '.join(missing)}")
                continue

            stats_a = fetch_key_stats(sym_a)
            if self._stop.is_set() or self._current_generation() != generation:
                continue
            stats_b = fetch_key_stats(sym_b)
            if self._stop.is_set() or self._current_generation() != generation:
                continue

            self.ready.emit(generation, bars_a, bars_b, stats_a, stats_b)


class _CompareCanvas(QWidget):
    """Paints both symbols' percent-change series on one shared axis."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._state = "empty"  # "empty" | "loading" | "error" | "data"
        self._error = ""
        self._series = None    # full DataFrame: index=timestamps, columns=[sym_a, sym_b], values=% change (Close-based)
        self._ohlc_a = None    # full DataFrame: Open/High/Low/Close normalized to the same % scale, symbol A
        self._ohlc_b = None    # ...symbol B
        self._symbols = ("", "")
        self._hover_x = None
        self._chart_type = "line"  # "line" | "candlestick"

        # None/None means "show the full fetched range" -- otherwise these are
        # float index bounds into self._series/_ohlc_a/_ohlc_b (same length,
        # same index) defining the zoomed/panned window. Kept as floats so
        # incremental trackpad deltas accumulate instead of being rounded away.
        self._view_start = None
        self._view_end = None
        self._dragging = False
        self._drag_start_x = None
        self._drag_start_view = None
        # Mouse mode (default): wheel notches zoom in/out.
        # Trackpad mode: pinch (QNativeGestureEvent) zooms, two-finger swipe pans.
        self._trackpad_mode = False

    def set_loading(self):
        self._state = "loading"
        self._series = None
        self._ohlc_a = None
        self._ohlc_b = None
        self._reset_zoom(repaint=False)
        self.update()

    def set_error(self, message):
        self._state = "error"
        self._error = message
        self._series = None
        self._ohlc_a = None
        self._ohlc_b = None
        self._reset_zoom(repaint=False)
        self.update()

    def set_chart_type(self, chart_type: str):
        self._chart_type = chart_type
        self.update()

    def set_trackpad_mode(self, enabled: bool):
        self._trackpad_mode = enabled

    def set_data(self, line_series: pd.DataFrame, ohlc_a: pd.DataFrame, ohlc_b: pd.DataFrame, symbols):
        self._series = line_series
        self._ohlc_a = ohlc_a
        self._ohlc_b = ohlc_b
        self._symbols = symbols
        self._state = "data"
        self._reset_zoom(repaint=False)
        self.update()

    # --- zoom / pan ----------------------------------------------------------

    def _full_n(self):
        return len(self._series) if self._series is not None else 0

    def _view_range(self):
        n = self._full_n()
        if n == 0:
            return 0, 0
        start = self._view_start if self._view_start is not None else 0
        end = self._view_end if self._view_end is not None else n
        start = max(0, min(int(round(start)), n))
        end = max(start + 1, min(int(round(end)), n))
        return start, end

    def _raw_view_range(self):
        n = self._full_n()
        start = self._view_start if self._view_start is not None else 0.0
        end = self._view_end if self._view_end is not None else float(n)
        return float(start), float(end)

    def _windowed(self):
        """(line_series, ohlc_a, ohlc_b) sliced to the current zoom/pan window."""
        if self._series is None:
            return None, None, None
        start, end = self._view_range()
        return self._series.iloc[start:end], self._ohlc_a.iloc[start:end], self._ohlc_b.iloc[start:end]

    def _reset_zoom(self, repaint=True):
        self._view_start = None
        self._view_end = None
        if repaint:
            self.update()

    def _on_wheel(self, event):
        if self._full_n() < 2:
            return
        cursor_x = event.position().x()

        if not self._trackpad_mode:
            delta_y = event.angleDelta().y()
            if delta_y:
                factor = 0.85 if delta_y > 0 else 1 / 0.85
                self._zoom_by_factor(factor, cursor_x)
            return

        # Trackpad mode: real pinch arrives separately via a native gesture
        # event (see event() below); a plain wheel here is a two-finger pan.
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()
        dx = pixel_delta.x() if not pixel_delta.isNull() else angle_delta.x() / 8.0
        if dx:
            self._on_trackpad_pan(dx)

    def _on_trackpad_pan(self, dx):
        n_total = self._full_n()
        if n_total < 2:
            return
        start, end = self._raw_view_range()
        visible = end - start
        usable = max(self._plot_rect().width(), 1)
        bar_delta = -dx / usable * visible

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
        self.update()

    def _on_pinch_zoom(self, value, cursor_x):
        if self._full_n() < 2 or not value:
            return
        value = max(-0.9, min(0.9, value)) * _PINCH_SENSITIVITY
        factor = 1.0 / (1.0 + value)
        self._zoom_by_factor(factor, cursor_x)

    def _zoom_by_factor(self, factor, cursor_x):
        n_total = self._full_n()
        start, end = self._raw_view_range()
        visible = end - start

        rect = self._plot_rect()
        frac = 0.5
        if rect.width() > 0:
            frac = min(max((cursor_x - rect.left()) / rect.width(), 0.0), 1.0)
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
        self.update()

    def _on_drag_start(self, x):
        if self._full_n() < 2:
            return
        self._dragging = True
        self._drag_start_x = x
        self._drag_start_view = self._raw_view_range()
        self.setCursor(Qt.ClosedHandCursor)

    def _on_drag_move(self, x):
        if not self._dragging or self._full_n() < 2:
            return
        start, end = self._drag_start_view
        visible = end - start
        usable = max(self._plot_rect().width(), 1)
        bar_delta = -(x - self._drag_start_x) / usable * visible

        n_total = self._full_n()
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
        self.update()

    def _on_drag_end(self):
        self._dragging = False
        self._drag_start_view = None
        self.setCursor(Qt.ArrowCursor)

    # --- painting ----------------------------------------------------------

    def _plot_rect(self):
        # Extra left margin for the % axis labels, bottom for time labels.
        return QRectF(self.rect()).adjusted(52, 14, -14, -26)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._state in ("empty", "loading", "error"):
            text = {
                "empty": "Pick two stocks above to compare them.",
                "loading": "Loading…",
                "error": self._error or "Error",
            }[self._state]
            painter.setPen(QColor(theme.SELL if self._state == "error" else theme.MUTED))
            f = QFont(self.font())
            f.setPointSize(12)
            painter.setFont(f)
            painter.drawText(self.rect(), Qt.AlignCenter, text)
            painter.end()
            return

        series, ohlc_a, ohlc_b = self._windowed()
        rect = self._plot_rect()
        is_candles = self._chart_type == "candlestick" and ohlc_a is not None
        if is_candles:
            lo = float(min(ohlc_a["Low"].min(), ohlc_b["Low"].min()))
            hi = float(max(ohlc_a["High"].max(), ohlc_b["High"].max()))
        else:
            lo = float(series.min().min())
            hi = float(series.max().max())
        if hi == lo:
            hi += 1.0
            lo -= 1.0
        pad = (hi - lo) * 0.06
        lo -= pad
        hi += pad

        def y_at(v):
            return rect.top() + rect.height() * (1 - (v - lo) / (hi - lo))

        n = len(series)

        def x_at(i):
            if n <= 1:
                return rect.left() + rect.width() / 2.0
            return rect.left() + rect.width() * i / (n - 1)

        # Gridlines + % labels
        grid_pen = QPen(QColor(theme.BORDER))
        grid_pen.setWidth(1)
        label_font = QFont(self.font())
        label_font.setPointSize(9)
        painter.setFont(label_font)
        steps = 4
        for s in range(steps + 1):
            v = lo + (hi - lo) * s / steps
            y = y_at(v)
            painter.setPen(grid_pen)
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(
                QRectF(0, y - 8, rect.left() - 6, 16),
                Qt.AlignRight | Qt.AlignVCenter,
                f"{v:+.1f}%",
            )

        # Zero line stands out when the range crosses it
        if lo < 0 < hi:
            zero_pen = QPen(QColor(theme.MUTED))
            zero_pen.setStyle(Qt.DashLine)
            painter.setPen(zero_pen)
            y0 = y_at(0.0)
            painter.drawLine(int(rect.left()), int(y0), int(rect.right()), int(y0))

        # Both series
        if is_candles:
            self._paint_candles(painter, x_at, y_at, n, ohlc_a, ohlc_b)
        else:
            for col, color in zip(series.columns, (COLOR_A, COLOR_B)):
                values = series[col]
                path = QPainterPath()
                started = False
                for i, v in enumerate(values):
                    if pd.isna(v):
                        continue
                    pt = QPointF(x_at(i), y_at(float(v)))
                    if not started:
                        path.moveTo(pt)
                        started = True
                    else:
                        path.lineTo(pt)
                pen = QPen(QColor(color))
                pen.setWidthF(2.2)
                painter.setPen(pen)
                painter.drawPath(path)

        # Time labels: window start / end
        painter.setPen(QColor(theme.MUTED))
        fmt = "%m-%d %H:%M" if (series.index[-1] - series.index[0]).days < 3 else "%Y-%m-%d"
        painter.drawText(
            QRectF(rect.left(), rect.bottom() + 6, rect.width() / 2, 16),
            Qt.AlignLeft, series.index[0].strftime(fmt),
        )
        painter.drawText(
            QRectF(rect.left() + rect.width() / 2, rect.bottom() + 6, rect.width() / 2, 16),
            Qt.AlignRight, series.index[-1].strftime(fmt),
        )

        # Hover crosshair with both values at the cursor's timestamp
        if self._hover_x is not None and rect.left() <= self._hover_x <= rect.right():
            i = round((self._hover_x - rect.left()) / max(1e-9, rect.width()) * (n - 1))
            i = max(0, min(n - 1, int(i)))
            x = x_at(i)
            cross_pen = QPen(QColor(theme.MUTED))
            cross_pen.setStyle(Qt.DotLine)
            painter.setPen(cross_pen)
            painter.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))

            lines = [series.index[i].strftime(fmt)]
            for col, color in zip(series.columns, (COLOR_A, COLOR_B)):
                v = series[col].iloc[i]
                if not pd.isna(v):
                    lines.append((col, float(v), color))

            box_w, line_h = 148, 18
            box_h = 8 + line_h * len(lines)
            bx = x + 10 if x + 10 + box_w <= rect.right() else x - 10 - box_w
            by = rect.top() + 6
            painter.setPen(QPen(QColor(theme.BORDER)))
            painter.setBrush(QColor(theme.SURFACE))
            painter.drawRoundedRect(QRectF(bx, by, box_w, box_h), 8, 8)
            ty = by + 4
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(QRectF(bx + 10, ty, box_w - 20, line_h), Qt.AlignVCenter, lines[0])
            ty += line_h
            for col, v, color in lines[1:]:
                painter.setPen(QColor(color))
                painter.drawText(
                    QRectF(bx + 10, ty, box_w - 20, line_h),
                    Qt.AlignVCenter, f"{col}  {v:+.2f}%",
                )
                ty += line_h

        painter.end()

    def _paint_candles(self, painter, x_at, y_at, n, ohlc_a, ohlc_b):
        """Draws both symbols' candles in the same slot, offset side-by-side.
        Border color identifies the symbol (green=A, amber=B); fill color is
        the usual up/down (green=close>=open, red=close<open)."""
        slot_w = (x_at(1) - x_at(0)) if n > 1 else 20.0
        body_w = max(1.5, slot_w * 0.32)
        offset = body_w * 0.7

        for ohlc, color, dx in (
            (ohlc_a, COLOR_A, -offset),
            (ohlc_b, COLOR_B, offset),
        ):
            pen = QPen(QColor(color))
            pen.setWidthF(1.2)
            for i in range(n):
                row = ohlc.iloc[i]
                o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
                if pd.isna(o) or pd.isna(h) or pd.isna(l) or pd.isna(c):
                    continue
                cx = x_at(i) + dx
                fill = QColor(theme.BUY if c >= o else theme.SELL)

                painter.setPen(pen)
                painter.drawLine(int(cx), int(y_at(float(h))), int(cx), int(y_at(float(l))))

                top = y_at(max(o, c))
                bottom = y_at(min(o, c))
                body_h = max(1.0, bottom - top)
                rect = QRectF(cx - body_w / 2, top, body_w, body_h)
                painter.fillRect(rect, fill)
                painter.setPen(pen)
                painter.drawRect(rect)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._on_drag_move(event.position().x())
        elif self._state == "data":
            self._hover_x = event.position().x()
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._on_drag_start(event.position().x())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._on_drag_end()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._reset_zoom()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event):
        self._on_wheel(event)
        event.accept()

    def event(self, event):
        if event.type() == QEvent.NativeGesture and event.gestureType() == Qt.ZoomNativeGesture:
            self._on_pinch_zoom(event.value(), event.position().x())
            return True
        return super().event(event)

    def leaveEvent(self, event):
        self._hover_x = None
        self.update()
        super().leaveEvent(event)


def _fmt_big(v):
    if v is None:
        return "—"
    v = float(v)
    for cut, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= cut:
            return f"{v / cut:,.2f}{suffix}"
    return f"{v:,.0f}"


def _fmt_price(v):
    return f"${v:,.2f}" if v is not None else "—"


# (label, stats-dict key or callable, formatter, higher_is_better | None)
_STAT_ROWS = [
    ("Price", "price", _fmt_price, None),
    ("Change today", "change_pct", lambda v: f"{v:+.2f}%" if v is not None else "—", True),
    ("Market cap", "market_cap", _fmt_big, None),
    ("P/E ratio", "pe", lambda v: f"{v:,.1f}" if v is not None else "—", False),
    ("Volume", "volume", _fmt_big, None),
    ("Avg volume", "avg_volume", _fmt_big, None),
    ("Day range", "day_range", str, None),
    ("52-week range", "week52_range", str, None),
]


class CompareWidget(QWidget):
    backRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._generation = 0
        self._timeframe = _COMPARE_DEFAULT_TIMEFRAME

        self._thread = CompareFetchThread()
        self._thread.ready.connect(self._on_ready)
        self._thread.failed.connect(self._on_failed)
        self._thread.start()

        self._build_ui()

    # --- UI ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setSpacing(12)

        # Header: back + title + symbol pickers
        header = QHBoxLayout()
        back_btn = QPushButton("← Back")
        back_btn.setToolTip("Return to the charts grid (Esc works too).")
        back_btn.clicked.connect(self.backRequested.emit)
        header.addWidget(back_btn)

        title = QLabel("◇ Compare")
        title.setStyleSheet(theme.title_label_style())
        header.addWidget(title)
        header.addSpacing(16)

        self.combo_a = self._symbol_combo(COLOR_A)
        self.combo_b = self._symbol_combo(COLOR_B)
        vs = QLabel("vs")
        vs.setStyleSheet(theme.hint_label_style())
        header.addWidget(self.combo_a)
        header.addWidget(vs)
        header.addWidget(self.combo_b)
        header.addStretch()
        root.addLayout(header)

        # Chart type + timeframes
        controls = QHBoxLayout()
        self._chart_toggle = SegmentedToggle([("line", "Line"), ("candlestick", "Candles")], active="line")
        self._chart_toggle.toggled.connect(self._on_chart_type_toggled)
        controls.addWidget(self._chart_toggle)
        controls.addSpacing(16)

        self._tf_group = QButtonGroup(self)
        self._tf_group.setExclusive(True)
        for tf in TIMEFRAME_ORDER:
            btn = QPushButton(tf)
            btn.setObjectName("toggleBtn")
            btn.setCheckable(True)
            if tf == self._timeframe:
                btn.setChecked(True)
            self._tf_group.addButton(btn)
            controls.addWidget(btn)
        self._tf_group.buttonClicked.connect(self._on_timeframe_clicked)
        controls.addStretch()

        self.trackpad_btn = QPushButton("Trackpad")
        self.trackpad_btn.setProperty("subtle", True)
        self.trackpad_btn.setCheckable(True)
        self.trackpad_btn.setToolTip(
            "Optimize chart gestures for a trackpad: pinch to zoom, "
            "two-finger swipe to pan. Off = mouse wheel zooms.\n\n"
            "Scroll/pinch to zoom, drag to pan, double-click to reset."
        )
        self.trackpad_btn.clicked.connect(self._on_trackpad_toggled)
        controls.addWidget(self.trackpad_btn)

        root.addLayout(controls)

        # Legend / performance summary line
        legend = QHBoxLayout()
        self.legend_a = QLabel("")
        self.legend_a.setStyleSheet(f"color: {COLOR_A}; font-weight: 700; background: transparent;")
        self.legend_b = QLabel("")
        self.legend_b.setStyleSheet(f"color: {COLOR_B}; font-weight: 700; background: transparent;")
        self.verdict = QLabel("")
        self.verdict.setStyleSheet(theme.hint_label_style())
        legend.addWidget(self.legend_a)
        legend.addSpacing(18)
        legend.addWidget(self.legend_b)
        legend.addSpacing(18)
        legend.addWidget(self.verdict)
        legend.addStretch()
        root.addLayout(legend)

        # Chart
        self.canvas = _CompareCanvas()
        root.addWidget(self.canvas, stretch=1)

        # Head-to-head stats
        self.stats_table = QTableWidget(len(_STAT_ROWS), 3)
        self.stats_table.setHorizontalHeaderLabels(["", "", ""])
        self.stats_table.verticalHeader().setVisible(False)
        self.stats_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.stats_table.setSelectionMode(QTableWidget.NoSelection)
        self.stats_table.setAlternatingRowColors(True)
        self.stats_table.setFocusPolicy(Qt.NoFocus)
        hh = self.stats_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.stats_table.verticalHeader().setDefaultSectionSize(34)
        self.stats_table.setFixedHeight(34 * len(_STAT_ROWS) + 40)
        root.addWidget(self.stats_table)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _symbol_combo(self, color):
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.NoInsert)
        combo.setMinimumWidth(120)
        # Style the combo box itself (not the internal QLineEdit) so it keeps
        # the padding/min-height from the app-wide QComboBox rule -- styling
        # the child line edit directly strips that box model and clips text.
        combo.setStyleSheet(f"QComboBox {{ color: {color}; font-weight: 700; }}")
        combo.lineEdit().returnPressed.connect(self._refetch)
        combo.activated.connect(lambda _i: self._refetch())
        return combo

    # --- public API ------------------------------------------------------------

    def set_universe(self, symbols, initial_a=None, initial_b=None):
        """Populate the pickers (watchlist + holdings) and kick off a fetch."""
        for combo, initial in ((self.combo_a, initial_a), (self.combo_b, initial_b)):
            current = combo.currentText().strip().upper()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(symbols)
            pick = initial or current
            if pick and pick in symbols:
                combo.setCurrentText(pick)
            combo.blockSignals(False)

        # Default to the first two distinct symbols when nothing is chosen yet.
        if not initial_a and not initial_b and len(symbols) >= 2:
            if self.combo_a.currentText() == self.combo_b.currentText():
                self.combo_a.setCurrentIndex(0)
                self.combo_b.setCurrentIndex(1)
        self._refetch()

    def shutdown(self):
        self._thread.stop()
        self._thread.wait(5000)

    # --- interactions ------------------------------------------------------------

    def _symbols(self):
        return (
            self.combo_a.currentText().strip().upper(),
            self.combo_b.currentText().strip().upper(),
        )

    def _on_chart_type_toggled(self, chart_type):
        self.canvas.set_chart_type(chart_type)

    def _on_trackpad_toggled(self):
        self.canvas.set_trackpad_mode(self.trackpad_btn.isChecked())

    def _on_timeframe_clicked(self, btn):
        self._timeframe = btn.text()
        self._refetch()

    def _refetch(self):
        sym_a, sym_b = self._symbols()
        if not sym_a or not sym_b:
            return
        if sym_a == sym_b:
            self.canvas.set_error("Pick two different stocks.")
            return
        self._generation += 1
        self.canvas.set_loading()
        self.legend_a.setText(sym_a)
        self.legend_b.setText(sym_b)
        self.verdict.setText("")
        self._thread.request(self._generation, sym_a, sym_b, self._timeframe)

    # --- thread callbacks ------------------------------------------------------------

    def _on_failed(self, generation, message):
        if generation != self._generation:
            return
        self.canvas.set_error(message)

    def _on_ready(self, generation, bars_a, bars_b, stats_a, stats_b):
        if generation != self._generation:
            return

        # Align on the union of timestamps, forward-fill gaps (e.g. one symbol
        # halted or thinly traded), then normalize each to % from its first bar.
        joined = pd.concat(
            [
                bars_a.bars["Close"].rename(bars_a.symbol),
                bars_b.bars["Close"].rename(bars_b.symbol),
            ],
            axis=1,
        ).sort_index().ffill().dropna()
        if len(joined) < 2:
            self.canvas.set_error("Not enough overlapping data to compare.")
            return
        base_a, base_b = float(joined.iloc[0, 0]), float(joined.iloc[0, 1])
        normalized = (joined / joined.iloc[0] - 1.0) * 100.0

        # Candle mode needs full OHLC on the same aligned axis, normalized to
        # the same % scale as the line series so both modes share one y-axis.
        def _norm_ohlc(bars, base):
            ohlc = bars.bars[["Open", "High", "Low", "Close"]].reindex(joined.index, method="ffill")
            return (ohlc / base - 1.0) * 100.0

        ohlc_a = _norm_ohlc(bars_a, base_a)
        ohlc_b = _norm_ohlc(bars_b, base_b)

        self.canvas.set_data(normalized, ohlc_a, ohlc_b, (bars_a.symbol, bars_b.symbol))

        pct_a = float(normalized.iloc[-1, 0])
        pct_b = float(normalized.iloc[-1, 1])
        self.legend_a.setText(f"● {bars_a.symbol}  {pct_a:+.2f}%")
        self.legend_b.setText(f"● {bars_b.symbol}  {pct_b:+.2f}%")
        lead, lag = (bars_a.symbol, bars_b.symbol) if pct_a >= pct_b else (bars_b.symbol, bars_a.symbol)
        self.verdict.setText(
            f"{lead} is ahead by {abs(pct_a - pct_b):.2f} points over this window ({self._timeframe})."
        )

        self._fill_stats(bars_a, bars_b, stats_a or {}, stats_b or {})

    # --- stats table ------------------------------------------------------------

    def _fill_stats(self, bars_a, bars_b, stats_a, stats_b):
        def enrich(bars, stats):
            d = dict(stats)
            d["price"] = bars.price
            d["change_pct"] = bars.change_pct
            lo, hi = d.get("day_low"), d.get("day_high")
            d["day_range"] = f"${lo:,.2f} – ${hi:,.2f}" if lo and hi else "—"
            lo, hi = d.get("week52_low"), d.get("week52_high")
            d["week52_range"] = f"${lo:,.2f} – ${hi:,.2f}" if lo and hi else "—"
            return d

        a, b = enrich(bars_a, stats_a), enrich(bars_b, stats_b)

        self.stats_table.setHorizontalHeaderLabels(["", bars_a.symbol, bars_b.symbol])
        bold = QFont()
        bold.setBold(True)

        for row, (label, key, fmt, higher_better) in enumerate(_STAT_ROWS):
            va, vb = a.get(key), b.get(key)

            item_l = QTableWidgetItem(label)
            item_l.setForeground(QColor(theme.MUTED))
            self.stats_table.setItem(row, 0, item_l)

            winner = None
            if higher_better is not None and va is not None and vb is not None and va != vb:
                winner = 1 if (va > vb) == higher_better else 2

            for col, (v, color) in enumerate(((va, COLOR_A), (vb, COLOR_B)), start=1):
                item = QTableWidgetItem(fmt(v))
                item.setTextAlignment(Qt.AlignCenter)
                if winner == col:
                    item.setFont(bold)
                    item.setForeground(QColor(color))
                self.stats_table.setItem(row, col, item)
