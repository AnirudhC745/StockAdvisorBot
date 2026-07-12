from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from app.ui import theme


class _MiniChartCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(90)
        self.setMaximumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self._chart_type = "line"
        self._chart_bars = None
        self._state = "empty"  # "empty" | "loading" | "error" | "data"
        self._error_message = ""

    def set_loading(self):
        self._state = "loading"
        self._chart_bars = None
        self.update()

    def set_error(self, message: str):
        self._state = "error"
        self._error_message = message
        self._chart_bars = None
        self.update()

    def set_chart_type(self, chart_type: str):
        self._chart_type = chart_type
        self.update()

    def set_data(self, chart_bars):
        self._chart_bars = chart_bars
        self._state = "data"
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self._state == "loading":
            self._paint_placeholder(painter, "Loading…")
            painter.end()
            return

        if self._state == "error":
            self._paint_placeholder(painter, self._error_message or "Error", is_error=True)
            painter.end()
            return

        bars = getattr(self._chart_bars, "bars", None) if self._chart_bars is not None else None
        if bars is None or len(bars) == 0:
            self._paint_placeholder(painter, "No data")
            painter.end()
            return

        if self._chart_type == "candlestick":
            self._paint_candlesticks(painter, bars)
        else:
            self._paint_line(painter, bars)

        painter.end()

    def _paint_placeholder(self, painter: QPainter, text: str, is_error: bool = False):
        color = theme.SELL if is_error else theme.MUTED
        painter.setPen(QColor(color))
        font = QFont(self.font())
        font.setPointSize(11)
        painter.setFont(font)
        rect = self.rect()
        elided = painter.fontMetrics().elidedText(text, Qt.ElideRight, rect.width() - 16)
        painter.drawText(rect, Qt.AlignCenter, elided)

    def _plot_rect(self):
        margin = 10
        return self.rect().adjusted(margin, margin, -margin, -margin)

    def _paint_last_price_line(self, painter: QPainter, y: float, rect):
        pen = QPen(QColor(theme.BORDER))
        pen.setWidth(1)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.drawLine(rect.left(), int(y), rect.right(), int(y))

    def _line_color(self):
        chart_bars = self._chart_bars
        change_pct = getattr(chart_bars, "change_pct", None) if chart_bars is not None else None
        if change_pct is not None and change_pct < 0:
            return theme.SELL
        return theme.BUY

    def _paint_line(self, painter: QPainter, bars):
        rect = self._plot_rect()
        closes = bars["Close"]
        if len(closes) == 1:
            lo = hi = float(closes.iloc[0])
            lo -= 1
            hi += 1
        else:
            lo = float(closes.min())
            hi = float(closes.max())
            if hi == lo:
                hi += 1
                lo -= 1

        n = len(closes)
        color = self._line_color()

        def x_at(i):
            if n <= 1:
                return rect.left() + rect.width() / 2.0
            return rect.left() + (rect.width() * i) / (n - 1)

        def y_at(v):
            return rect.top() + rect.height() * (1 - (v - lo) / (hi - lo))

        path = QPainterPath()
        points = [(x_at(i), y_at(float(v))) for i, v in enumerate(closes)]
        path.moveTo(points[0][0], points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, y)

        fill_path = QPainterPath(path)
        fill_path.lineTo(points[-1][0], rect.bottom())
        fill_path.lineTo(points[0][0], rect.bottom())
        fill_path.closeSubpath()

        fill_color = QColor(color)
        fill_color.setAlpha(40)
        gradient = QLinearGradient(0, rect.top(), 0, rect.bottom())
        gradient.setColorAt(0.0, fill_color)
        transparent = QColor(color)
        transparent.setAlpha(0)
        gradient.setColorAt(1.0, transparent)
        painter.fillPath(fill_path, gradient)

        last_y = points[-1][1]
        self._paint_last_price_line(painter, last_y, rect)

        pen = QPen(QColor(color))
        pen.setWidthF(2)
        painter.setPen(pen)
        painter.drawPath(path)

    def _paint_candlesticks(self, painter: QPainter, bars):
        rect = self._plot_rect()
        n = len(bars)

        lo = float(bars["Low"].min())
        hi = float(bars["High"].max())
        if hi == lo:
            hi += 1
            lo -= 1

        def y_at(v):
            return rect.top() + rect.height() * (1 - (v - lo) / (hi - lo))

        slot_w = rect.width() / n
        body_w = max(1.0, slot_w * 0.6)

        last_close = float(bars["Close"].iloc[-1])
        self._paint_last_price_line(painter, y_at(last_close), rect)

        for i in range(n):
            row = bars.iloc[i]
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            color = theme.BUY if c >= o else theme.SELL
            cx = rect.left() + slot_w * i + slot_w / 2.0

            pen = QPen(QColor(color))
            pen.setWidthF(1)
            painter.setPen(pen)
            painter.drawLine(int(cx), int(y_at(h)), int(cx), int(y_at(l)))

            top = y_at(max(o, c))
            bottom = y_at(min(o, c))
            body_height = max(1.0, bottom - top)
            painter.fillRect(
                int(cx - body_w / 2), int(top), int(body_w), int(body_height), QColor(color)
            )


class MiniChartWidget(QFrame):
    doubleClicked = Signal(str)

    def __init__(self, symbol: str, parent=None):
        super().__init__(parent)
        self._symbol = symbol
        self._chart_bars = None
        self.setObjectName("chartCard")
        self.setMinimumSize(220, 150)
        self.setMaximumHeight(230)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)

        self._symbol_label = QLabel(symbol)
        self._symbol_label.setStyleSheet(
            f"font-weight: 700; font-size: 14px; color: {theme.TEXT}; background: transparent;"
        )
        header.addWidget(self._symbol_label)

        self._price_label = QLabel("--")
        self._price_label.setStyleSheet(
            f"font-weight: 600; font-size: 13px; color: {theme.TEXT}; background: transparent;"
        )
        header.addWidget(self._price_label)

        header.addStretch(1)

        self._change_label = QLabel("--")
        self._change_label.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
        header.addWidget(self._change_label)

        layout.addLayout(header)

        self._canvas = _MiniChartCanvas(self)
        layout.addWidget(self._canvas, 1)

    def mouseDoubleClickEvent(self, event):
        super().mouseDoubleClickEvent(event)
        self.doubleClicked.emit(self._symbol)

    def set_loading(self):
        self._chart_bars = None
        self._price_label.setText("--")
        self._change_label.setText("--")
        self._change_label.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
        self._canvas.set_loading()

    def set_error(self, message: str):
        self._chart_bars = None
        self._price_label.setText("--")
        short = message if len(message) <= 40 else message[:37] + "..."
        self._change_label.setText(short)
        self._change_label.setStyleSheet(f"color: {theme.SELL}; background: transparent;")
        self._canvas.set_error(f"⚠ {self._symbol}: {message}")

    def set_chart_type(self, chart_type: str):
        self._canvas.set_chart_type(chart_type)

    def set_data(self, chart_bars):
        self._chart_bars = chart_bars
        self._symbol_label.setText(getattr(chart_bars, "symbol", self._symbol) or self._symbol)

        price = getattr(chart_bars, "price", None)
        self._price_label.setText(f"{price:,.2f}" if price is not None else "--")

        change_pct = getattr(chart_bars, "change_pct", None)
        change_amt = getattr(chart_bars, "change_amt", None)
        if change_pct is None:
            self._change_label.setText("--")
            self._change_label.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
        else:
            color = theme.BUY if change_pct >= 0 else theme.SELL
            sign = "+" if change_pct >= 0 else ""
            amt_sign = "+" if (change_amt or 0) >= 0 else ""
            amt_text = f"{amt_sign}${change_amt:,.2f}" if change_amt is not None else "--"
            self._change_label.setText(f"{sign}{change_pct:.2f}%  ({amt_text})")
            self._change_label.setStyleSheet(f"color: {color}; background: transparent;")

        self._canvas.set_data(chart_bars)
