"""Shared pyqtgraph candlestick item — the single candle renderer for the app.

Bars are drawn at integer x = bar index (not timestamp), so weekend/overnight
gaps never distort spacing — matching the app's long-standing index-spaced
convention. The whole set is baked into one QPicture and replayed each paint,
so pan/zoom stays cheap even with thousands of candles (the ViewBox transforms
the picture rather than us re-drawing per bar).
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPicture

from app.ui import theme


class CandlestickItem(pg.GraphicsObject):
    def __init__(self, body_frac: float = 0.7):
        super().__init__()
        self._picture = QPicture()
        self._body_half = body_frac / 2.0
        self.set_data(None)

    def set_data(self, ohlc: dict | None):
        """ohlc: {"open","high","low","close"} numpy arrays, or None to clear."""
        self._picture = QPicture()
        if ohlc is not None and len(ohlc.get("close", ())):
            self._render(ohlc)
        self.prepareGeometryChange()
        self.informViewBoundsChanged()
        self.update()

    def _render(self, ohlc):
        opens = np.asarray(ohlc["open"], dtype=float)
        highs = np.asarray(ohlc["high"], dtype=float)
        lows = np.asarray(ohlc["low"], dtype=float)
        closes = np.asarray(ohlc["close"], dtype=float)
        n = len(closes)

        up = QColor(theme.BUY)
        down = QColor(theme.SELL)
        w = self._body_half
        painter = QPainter(self._picture)
        painter.setRenderHint(QPainter.Antialiasing)

        for i in range(n):
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
                continue
            color = up if c >= o else down
            painter.setPen(QPen(color, 0))
            # wick
            if np.isfinite(h) and np.isfinite(l):
                painter.drawLine(QPointF(i, l), QPointF(i, h))
            # body
            painter.setBrush(QBrush(color))
            body_bottom = min(o, c)
            height = abs(c - o)
            if height <= 0:
                painter.drawLine(QPointF(i - w, o), QPointF(i + w, o))
            else:
                painter.drawRect(QRectF(i - w, body_bottom, w * 2, height))
        painter.end()

    def paint(self, painter, *args):
        painter.drawPicture(0, 0, self._picture)

    def boundingRect(self):
        return QRectF(self._picture.boundingRect())
