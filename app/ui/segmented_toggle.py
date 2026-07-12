from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.ui import theme


class SegmentedToggle(QWidget):
    """A compact pill-shaped switch for choosing between a small set of
    mutually-exclusive options (e.g. Line vs Candles), instead of two
    separate buttons competing for attention."""

    toggled = Signal(str)

    def __init__(self, options, active=None, parent=None):
        super().__init__(parent)
        self._options = list(options)  # [(key, label), ...]
        self._active = active if active is not None else self._options[0][0]
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._font = QFont()
        self._font.setPointSize(11)
        self._font.setBold(True)
        self.setFixedHeight(30)
        self.setMinimumWidth(70 * len(self._options))

    def sizeHint(self):
        return QSize(70 * len(self._options), 30)

    def active(self):
        return self._active

    def set_active(self, key, emit=False):
        if key == self._active:
            return
        self._active = key
        self.update()
        if emit:
            self.toggled.emit(key)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = rect.height() / 2.0

        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(QBrush(QColor(theme.SURFACE_2)))
        painter.drawRoundedRect(rect, radius, radius)

        n = len(self._options)
        seg_w = rect.width() / n
        idx = next((i for i, (k, _) in enumerate(self._options) if k == self._active), 0)

        pad = 3.0
        active_rect = QRectF(rect.left() + idx * seg_w + pad, rect.top() + pad, seg_w - 2 * pad, rect.height() - 2 * pad)
        painter.setPen(QPen(QColor(theme.GREEN), 1))
        painter.setBrush(QBrush(QColor(theme.GREEN_TINT)))
        painter.drawRoundedRect(active_rect, active_rect.height() / 2.0, active_rect.height() / 2.0)

        painter.setFont(self._font)
        for i, (key, label) in enumerate(self._options):
            color = theme.GREEN if key == self._active else theme.MUTED
            painter.setPen(QColor(color))
            seg_rect = QRectF(rect.left() + i * seg_w, rect.top(), seg_w, rect.height())
            painter.drawText(seg_rect, Qt.AlignCenter, label)

        painter.end()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        n = len(self._options)
        seg_w = self.width() / n
        idx = min(n - 1, max(0, int(event.position().x() // seg_w)))
        self.set_active(self._options[idx][0], emit=True)
        super().mousePressEvent(event)
