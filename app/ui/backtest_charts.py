"""Custom-painted charts for the Backtest tab.

EquityCanvas   – portfolio vs benchmark lines, buy/sell trade markers, hover
                 crosshair with tooltip, wheel zoom (x), drag pan,
                 double-click to reset, per-trade highlighting.
DrawdownCanvas – filled underwater (drawdown %) curve, hover readout.
HeatmapCanvas  – parameter heatmap (x/y params -> metric color) with hover.

All three are pure QWidget paintEvent implementations (no extra deps), styled
on the app's dark theme.
"""

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from app.ui import theme

_GRID = QColor("#1d222c")
_AXIS_TEXT = QColor(theme.MUTED)
_EQUITY = QColor(theme.GREEN)
_BENCH = QColor("#8b93a3")
_CROSS = QColor("#3b4254")
_TOOLTIP_BG = QColor(20, 23, 30, 235)
_BUY_MARK = QColor(theme.GREEN)
_SELL_MARK = QColor(theme.RED)
_HILITE = QColor("#eab308")


class _PannableCanvas(QWidget):
    """Shared x-window pan/zoom/hover state over a list of samples."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._n = 0
        self._view = (0, 0)         # [start, end) indices into the series
        self._hover_x = None        # pixel x of the crosshair
        self._drag_start = None
        self._drag_view = None

    # --- view helpers ---
    def _reset_view(self):
        self._view = (0, self._n)
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(8, 8, self.width() - 16 - 64, self.height() - 16 - 20)

    def _x_to_px(self, i, rect):
        s, e = self._view
        span = max(1, e - s - 1)
        return rect.left() + (i - s) / span * rect.width()

    def _px_to_x(self, px, rect):
        s, e = self._view
        span = max(1, e - s - 1)
        return int(round(s + (px - rect.left()) / max(1e-9, rect.width()) * span))

    # --- interaction ---
    def wheelEvent(self, event):
        if self._n < 4:
            return
        rect = self._plot_rect()
        anchor = self._px_to_x(event.position().x(), rect)
        s, e = self._view
        factor = 0.85 if event.angleDelta().y() > 0 else 1 / 0.85
        width = max(10, int((e - s) * factor))
        left = int(anchor - (anchor - s) * width / max(1, e - s))
        left = max(0, min(left, self._n - width))
        self._view = (left, min(self._n, left + width))
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_start = event.position().x()
            self._drag_view = self._view
            self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self._drag_start = None
        self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event):
        self._reset_view()

    def leaveEvent(self, event):
        self._hover_x = None
        self.update()

    def mouseMoveEvent(self, event):
        rect = self._plot_rect()
        if self._drag_start is not None and self._n:
            s, e = self._drag_view
            span = e - s
            shift = int((self._drag_start - event.position().x())
                        / max(1e-9, rect.width()) * span)
            left = max(0, min(s + shift, self._n - span))
            self._view = (left, left + span)
        self._hover_x = event.position().x()
        self.update()

    # --- painting helpers ---
    def _paint_frame(self, p: QPainter, rect: QRectF):
        p.fillRect(self.rect(), QColor(theme.BG))
        p.setPen(QPen(_GRID, 1))
        for k in range(5):
            y = rect.top() + rect.height() * k / 4
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))


class EquityCanvas(_PannableCanvas):
    """Equity + benchmark curves with trade markers."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(220)
        self._dates = []
        self._equity = []
        self._bench = []
        self._trades = []            # list of (entry_i, exit_i, is_win, trade)
        self._highlight = None       # index into self._trades

    def set_result(self, daily, trades):
        self._dates = [ts.date() for ts in daily.index]
        self._equity = list(daily["equity"])
        bench = daily.get("benchmark")
        self._bench = [] if bench is None or bench.isna().all() else list(bench)
        pos = {ts: i for i, ts in enumerate(daily.index)}
        self._trades = []
        for t in trades:
            ei = pos.get(t.entry_date)
            xi = pos.get(t.exit_date)
            if ei is not None and xi is not None:
                self._trades.append((ei, xi, t.pnl > 0, t))
        self._n = len(self._equity)
        self._highlight = None
        self._reset_view()

    def highlight_trade(self, trade):
        self._highlight = None
        for k, (_ei, _xi, _w, t) in enumerate(self._trades):
            if t is trade:
                self._highlight = k
                break
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = self._plot_rect()
        self._paint_frame(p, rect)
        if self._n < 2:
            p.setPen(_AXIS_TEXT)
            p.drawText(self.rect(), Qt.AlignCenter, "Run a backtest to see the equity curve")
            return

        s, e = self._view
        window = self._equity[s:e]
        lows = [v for v in window if v == v]
        bench_window = self._bench[s:e] if self._bench else []
        lows += [v for v in bench_window if v == v]
        if not lows:
            return
        vmin, vmax = min(lows), max(lows)
        pad = (vmax - vmin) * 0.06 or max(1.0, vmax * 0.02)
        vmin, vmax = vmin - pad, vmax + pad

        def y_px(v):
            return rect.bottom() - (v - vmin) / (vmax - vmin) * rect.height()

        # benchmark first (behind)
        if self._bench:
            p.setPen(QPen(_BENCH, 1.2, Qt.DashLine))
            self._draw_line(p, rect, self._bench, s, e, y_px)
        p.setPen(QPen(_EQUITY, 1.8))
        self._draw_line(p, rect, self._equity, s, e, y_px)

        # trade markers
        for k, (ei, xi, win, _t) in enumerate(self._trades):
            hil = k == self._highlight
            for i, color, up in ((ei, _BUY_MARK, True), (xi, _SELL_MARK, False)):
                if not (s <= i < e):
                    continue
                x = self._x_to_px(i, rect)
                y = y_px(self._equity[i])
                self._marker(p, x, y, color if not hil else _HILITE, up, big=hil)
            if hil and s <= ei < e and s <= xi < e:
                p.setPen(QPen(_HILITE, 1, Qt.DotLine))
                p.drawLine(QPointF(self._x_to_px(ei, rect), rect.top()),
                           QPointF(self._x_to_px(ei, rect), rect.bottom()))
                p.drawLine(QPointF(self._x_to_px(xi, rect), rect.top()),
                           QPointF(self._x_to_px(xi, rect), rect.bottom()))

        self._paint_axes(p, rect, vmin, vmax, s, e)
        self._paint_hover(p, rect, s, e, y_px)

    def _draw_line(self, p, rect, series, s, e, y_px):
        path = QPainterPath()
        started = False
        step = max(1, (e - s) // max(1, int(rect.width())))
        for i in range(s, e, step):
            v = series[i]
            if v != v:
                continue
            pt = QPointF(self._x_to_px(i, rect), y_px(v))
            if not started:
                path.moveTo(pt)
                started = True
            else:
                path.lineTo(pt)
        p.drawPath(path)

    def _marker(self, p, x, y, color, up, big=False):
        r = 5.5 if big else 3.5
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        pts = ([QPointF(x, y - r), QPointF(x - r, y + r), QPointF(x + r, y + r)]
               if up else
               [QPointF(x, y + r), QPointF(x - r, y - r), QPointF(x + r, y - r)])
        p.drawPolygon(pts)

    def _paint_axes(self, p, rect, vmin, vmax, s, e):
        p.setPen(_AXIS_TEXT)
        p.setFont(QFont(theme.FONT_FAMILY, 9))
        for k in range(5):
            v = vmax - (vmax - vmin) * k / 4
            y = rect.top() + rect.height() * k / 4
            p.drawText(QRectF(rect.right() + 4, y - 8, 60, 16),
                       Qt.AlignLeft | Qt.AlignVCenter, _fmt_money(v))
        if self._dates:
            for frac in (0.02, 0.5, 0.94):
                i = min(self._n - 1, s + int((e - s - 1) * frac))
                x = self._x_to_px(i, rect)
                p.drawText(QRectF(x - 40, rect.bottom() + 3, 84, 16),
                           Qt.AlignCenter, str(self._dates[i]))

    def _paint_hover(self, p, rect, s, e, y_px):
        if self._hover_x is None or not rect.contains(QPointF(self._hover_x, rect.center().y())):
            return
        i = max(s, min(e - 1, self._px_to_x(self._hover_x, rect)))
        x = self._x_to_px(i, rect)
        p.setPen(QPen(_CROSS, 1, Qt.DashLine))
        p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))

        lines = [str(self._dates[i]), f"Portfolio  {_fmt_money(self._equity[i])}"]
        if self._bench and self._bench[i] == self._bench[i]:
            lines.append(f"Benchmark  {_fmt_money(self._bench[i])}")
        _tooltip(p, rect, x, lines)


class DrawdownCanvas(_PannableCanvas):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(110)
        self._dates = []
        self._dd = []

    def set_drawdown(self, dd_series):
        self._dates = [ts.date() for ts in dd_series.index]
        self._dd = list(dd_series)
        self._n = len(self._dd)
        self._reset_view()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = self._plot_rect()
        self._paint_frame(p, rect)
        if self._n < 2:
            p.setPen(_AXIS_TEXT)
            p.drawText(self.rect(), Qt.AlignCenter, "Drawdown")
            return
        s, e = self._view
        window = [v for v in self._dd[s:e] if v == v]
        floor = min(window) if window else -1.0
        floor = min(floor, -0.5)

        def y_px(v):
            return rect.top() + (v / floor) * rect.height()

        path = QPainterPath(QPointF(self._x_to_px(s, rect), rect.top()))
        step = max(1, (e - s) // max(1, int(rect.width())))
        for i in range(s, e, step):
            path.lineTo(QPointF(self._x_to_px(i, rect), y_px(self._dd[i])))
        path.lineTo(QPointF(self._x_to_px(min(e - 1, self._n - 1), rect), rect.top()))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(239, 68, 68, 70))
        p.drawPath(path)
        p.setPen(QPen(QColor(theme.RED), 1.2))
        line = QPainterPath()
        started = False
        for i in range(s, e, step):
            pt = QPointF(self._x_to_px(i, rect), y_px(self._dd[i]))
            if not started:
                line.moveTo(pt)
                started = True
            else:
                line.lineTo(pt)
        p.drawPath(line)

        p.setPen(_AXIS_TEXT)
        p.setFont(QFont(theme.FONT_FAMILY, 9))
        for k in (0, 2, 4):
            v = floor * k / 4
            y = rect.top() + rect.height() * k / 4
            p.drawText(QRectF(rect.right() + 4, y - 8, 60, 16),
                       Qt.AlignLeft | Qt.AlignVCenter, f"{v:.1f}%")

        if self._hover_x is not None:
            i = max(s, min(e - 1, self._px_to_x(self._hover_x, rect)))
            x = self._x_to_px(i, rect)
            p.setPen(QPen(_CROSS, 1, Qt.DashLine))
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            _tooltip(p, rect, x, [str(self._dates[i]), f"Drawdown  {self._dd[i]:.2f}%"])


class HeatmapCanvas(QWidget):
    """Parameter heatmap: cell color = metric value, hover shows the number."""

    cellClicked = Signal(object, object)   # (x_value, y_value)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(220)
        self._x_vals = []
        self._y_vals = []
        self._grid = {}           # (x, y) -> float
        self._title = ""
        self._hover = None
        self._higher_is_better = True

    def set_data(self, x_vals, y_vals, grid, title, higher_is_better=True):
        self._x_vals, self._y_vals, self._grid = list(x_vals), list(y_vals), dict(grid)
        self._title = title
        self._higher_is_better = higher_is_better
        self._hover = None
        self.update()

    def _cell_rect(self, xi, yi, rect):
        w = rect.width() / max(1, len(self._x_vals))
        h = rect.height() / max(1, len(self._y_vals))
        return QRectF(rect.left() + xi * w, rect.top() + yi * h, w, h)

    def _plot_rect(self):
        return QRectF(56, 26, self.width() - 66, self.height() - 54)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.BG))
        rect = self._plot_rect()
        p.setPen(_AXIS_TEXT)
        p.setFont(QFont(theme.FONT_FAMILY, 10, QFont.Bold))
        p.drawText(QRectF(0, 2, self.width(), 20), Qt.AlignCenter, self._title)
        if not self._grid:
            p.setFont(QFont(theme.FONT_FAMILY, 9))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "\n\nRun an optimization to build the heatmap")
            return

        vals = [v for v in self._grid.values() if v is not None and v == v]
        if not vals:
            return
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0

        p.setFont(QFont(theme.FONT_FAMILY, 8))
        for yi, yv in enumerate(self._y_vals):
            for xi, xv in enumerate(self._x_vals):
                cell = self._cell_rect(xi, yi, rect)
                v = self._grid.get((xv, yv))
                if v is None or v != v:
                    p.fillRect(cell.adjusted(1, 1, -1, -1), QColor("#12151b"))
                    continue
                t = (v - lo) / span
                if not self._higher_is_better:
                    t = 1 - t
                color = _heat_color(t)
                p.fillRect(cell.adjusted(1, 1, -1, -1), color)
                if cell.width() > 34:
                    p.setPen(QColor(0, 0, 0, 180) if t > 0.55 else QColor(230, 233, 239, 200))
                    p.drawText(cell, Qt.AlignCenter, f"{v:.0f}")
        # axes labels
        p.setPen(_AXIS_TEXT)
        for xi, xv in enumerate(self._x_vals):
            cell = self._cell_rect(xi, 0, rect)
            p.drawText(QRectF(cell.left(), rect.bottom() + 4, cell.width(), 16),
                       Qt.AlignCenter, str(xv))
        for yi, yv in enumerate(self._y_vals):
            cell = self._cell_rect(0, yi, rect)
            p.drawText(QRectF(2, cell.top(), 50, cell.height()),
                       Qt.AlignRight | Qt.AlignVCenter, str(yv))
        # hover
        if self._hover:
            xi, yi = self._hover
            if xi < len(self._x_vals) and yi < len(self._y_vals):
                cell = self._cell_rect(xi, yi, rect)
                p.setPen(QPen(QColor(theme.TEXT), 1.5))
                p.setBrush(Qt.NoBrush)
                p.drawRect(cell.adjusted(1, 1, -1, -1))
                v = self._grid.get((self._x_vals[xi], self._y_vals[yi]))
                if v is not None:
                    _tooltip(p, rect, cell.center().x(),
                             [f"{self._x_vals[xi]} × {self._y_vals[yi]}", f"{v:.2f}"])

    def mouseMoveEvent(self, event):
        rect = self._plot_rect()
        if rect.contains(event.position()) and self._x_vals and self._y_vals:
            xi = int((event.position().x() - rect.left()) / rect.width() * len(self._x_vals))
            yi = int((event.position().y() - rect.top()) / rect.height() * len(self._y_vals))
            self._hover = (min(xi, len(self._x_vals) - 1), min(yi, len(self._y_vals) - 1))
        else:
            self._hover = None
        self.update()

    def mousePressEvent(self, event):
        if self._hover:
            xi, yi = self._hover
            self.cellClicked.emit(self._x_vals[xi], self._y_vals[yi])

    def leaveEvent(self, event):
        self._hover = None
        self.update()


def _heat_color(t: float) -> QColor:
    """0 -> deep red, 0.5 -> dim neutral, 1 -> bright green."""
    t = max(0.0, min(1.0, t))
    if t < 0.5:
        k = t / 0.5
        return QColor(int(160 + 40 * (1 - k)), int(40 + 60 * k), 48)
    k = (t - 0.5) / 0.5
    return QColor(int(100 - 70 * k), int(100 + 97 * k), int(48 + 46 * k))


def _fmt_money(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"${v / 1_000_000:.2f}M"
    if abs(v) >= 10_000:
        return f"${v / 1000:.1f}k"
    return f"${v:,.0f}"


def _tooltip(p: QPainter, rect: QRectF, x: float, lines: list):
    p.setFont(QFont(theme.FONT_FAMILY, 9))
    width = max(p.fontMetrics().horizontalAdvance(s) for s in lines) + 16
    height = len(lines) * 15 + 10
    tx = x + 10
    if tx + width > rect.right():
        tx = x - width - 10
    ty = rect.top() + 8
    p.setPen(QPen(QColor("#2a3040"), 1))
    p.setBrush(_TOOLTIP_BG)
    p.drawRoundedRect(QRectF(tx, ty, width, height), 4, 4)
    p.setPen(QColor(theme.TEXT))
    for k, line in enumerate(lines):
        p.drawText(QPointF(tx + 8, ty + 18 + k * 15), line)
