"""Compact chart preview for the Screener tab.

One canvas, four stacked panes sharing an x-axis: candlesticks + overlays
(EMA 20/50/200, VWAP intraday), volume, RSI(14), MACD(12,26,9). A hover
crosshair shows the bar's OHLC in the header. Data prep (prepare_preview) is
a pure function so the tab's worker thread can call it off the GUI thread.

For daily timeframes we fetch two years and *display* the requested window,
so EMA200/RSI/MACD are warmed up even on a 1-month view.
"""

import math

import numpy as np
import pandas as pd
import yfinance as yf
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.screener import indicators as ind
from app.ui import theme

TIMEFRAMES = ["1D", "5D", "1M", "3M", "6M", "YTD", "1Y", "2Y", "5Y"]

# timeframe -> (yf period, yf interval, display window in bars or None=all)
_SPECS = {
    "1D":  ("1d", "5m", None),
    "5D":  ("5d", "15m", None),
    "1M":  ("2y", "1d", 21),
    "3M":  ("2y", "1d", 63),
    "6M":  ("2y", "1d", 126),
    "YTD": ("2y", "1d", "ytd"),
    "1Y":  ("2y", "1d", 252),
    "2Y":  ("2y", "1d", None),
    "5Y":  ("5y", "1wk", None),
}

EMA_COLORS = {"EMA 20": "#eab308", "EMA 50": "#3b82f6", "EMA 200": "#a855f7"}
VWAP_COLOR = "#22d3ee"
MACD_COLOR = "#3b82f6"
MACD_SIGNAL_COLOR = "#eab308"


def prepare_preview(symbol: str, timeframe: str) -> dict:
    """Fetch + compute everything the canvas needs. Worker-thread safe.
    Raises on network failure; returns {} when the symbol has no data."""
    period, interval, window = _SPECS[timeframe]
    bars = yf.Ticker(symbol).history(period=period, interval=interval, prepost=False)
    if bars is None or bars.empty:
        return {}
    bars = bars.dropna(subset=["Close"])

    close = bars["Close"]
    overlays = {}
    if interval in ("5m", "15m"):
        typical = (bars["High"] + bars["Low"] + bars["Close"]) / 3
        cum_vol = bars["Volume"].cumsum().replace(0, np.nan)
        overlays["VWAP"] = ((typical * bars["Volume"]).cumsum() / cum_vol)
        overlays["EMA 20"] = ind.ema(close, 20)
    else:
        for span in (20, 50, 200):
            overlays[f"EMA {span}"] = ind.ema(close, span)

    rsi = ind.rsi_series(close, 14) if len(close) > 14 else None
    macd_line, macd_sig, macd_hist = ind.macd(close)

    # Slice the display window AFTER computing indicators on full history.
    if window == "ytd":
        keep = bars.index.year == bars.index[-1].year
    elif isinstance(window, int):
        keep = np.zeros(len(bars), dtype=bool)
        keep[-window:] = True
    else:
        keep = np.ones(len(bars), dtype=bool)

    view = bars.loc[keep]
    if len(view) < 2:
        view = bars
        keep = np.ones(len(bars), dtype=bool)

    price = float(close.iloc[-1])
    first = float(view["Close"].iloc[0])
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "bars": view,
        "overlays": {name: s.loc[keep].to_numpy(dtype=float)
                     for name, s in overlays.items()},
        "rsi": rsi.loc[keep].to_numpy(dtype=float) if rsi is not None else None,
        "macd": macd_line.loc[keep].to_numpy(dtype=float),
        "macd_signal": macd_sig.loc[keep].to_numpy(dtype=float),
        "macd_hist": macd_hist.loc[keep].to_numpy(dtype=float),
        "price": price,
        "change_pct": (price / first - 1.0) * 100.0 if first else math.nan,
    }


class _Canvas(QWidget):
    """All four panes in one paintEvent so x-coordinates always align."""

    PANES = (0.52, 0.14, 0.16, 0.18)  # price, volume, rsi, macd height shares
    AXIS_W = 54

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = None
        self._placeholder = "Select a stock to preview"
        self._hover_x = None
        self.setMouseTracking(True)
        self.setMinimumHeight(320)

    def set_payload(self, data: dict | None, placeholder: str = ""):
        self._data = data if data else None
        self._placeholder = placeholder
        self._hover_x = None
        self.update()

    def mouseMoveEvent(self, event):
        self._hover_x = event.position().x()
        self.update()

    def leaveEvent(self, event):
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    # ---- painting ----------------------------------------------------------

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(theme.SURFACE))

        if self._data is None:
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            return

        bars = self._data["bars"]
        n = len(bars)
        if n < 2:
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(self.rect(), Qt.AlignCenter, "Not enough data")
            return

        width = self.width() - self.AXIS_W
        heights = [share * self.height() for share in self.PANES]
        tops = np.concatenate([[0], np.cumsum(heights)])[:4]
        step = width / n
        half = max(0.5, min(step * 0.35, 6.0))

        opens = bars["Open"].to_numpy(dtype=float)
        highs = bars["High"].to_numpy(dtype=float)
        lows = bars["Low"].to_numpy(dtype=float)
        closes = bars["Close"].to_numpy(dtype=float)
        volumes = bars["Volume"].to_numpy(dtype=float)

        def x_at(i):
            return i * step + step / 2

        # --- price pane ---
        top, height = tops[0], heights[0]
        pad = height * 0.06
        overlay_vals = [v for arr in self._data["overlays"].values()
                        for v in arr if math.isfinite(v)]
        lo = min(np.nanmin(lows), min(overlay_vals) if overlay_vals else np.inf)
        hi = max(np.nanmax(highs), max(overlay_vals) if overlay_vals else -np.inf)
        span = (hi - lo) or 1.0

        def y_price(v):
            return top + pad + (hi - v) / span * (height - 2 * pad)

        self._grid(painter, top, height, lo, hi, y_price, money=True)

        up, down = QColor(theme.GREEN), QColor(theme.RED)
        for i in range(n):
            color = up if closes[i] >= opens[i] else down
            painter.setPen(QPen(color, 1))
            x = x_at(i)
            painter.drawLine(QPointF(x, y_price(highs[i])), QPointF(x, y_price(lows[i])))
            body_top = y_price(max(opens[i], closes[i]))
            body_h = max(1.0, abs(y_price(opens[i]) - y_price(closes[i])))
            painter.fillRect(QRectF(x - half, body_top, half * 2, body_h), color)

        for name, arr in self._data["overlays"].items():
            color = QColor(VWAP_COLOR if name == "VWAP" else EMA_COLORS.get(name, theme.TEXT))
            self._polyline(painter, arr, x_at, y_price, color)

        # legend
        painter.setFont(self.font())
        lx = 8
        for name in self._data["overlays"]:
            color = QColor(VWAP_COLOR if name == "VWAP" else EMA_COLORS.get(name, theme.TEXT))
            painter.setPen(color)
            painter.drawText(QPointF(lx, top + 16), name)
            lx += painter.fontMetrics().horizontalAdvance(name) + 14

        # --- volume pane ---
        top, height = tops[1], heights[1]
        vmax = np.nanmax(volumes) or 1.0
        for i in range(n):
            color = QColor(theme.GREEN if closes[i] >= opens[i] else theme.RED)
            color.setAlpha(150)
            bar_h = (volumes[i] / vmax) * (height - 6)
            x = x_at(i)
            painter.fillRect(QRectF(x - half, top + height - bar_h, half * 2, bar_h), color)
        self._pane_label(painter, top, "Volume")
        self._separator(painter, top)

        # --- RSI pane ---
        top, height = tops[2], heights[2]
        rsi = self._data["rsi"]

        def y_rsi(v):
            return top + 4 + (100 - v) / 100 * (height - 8)

        for level in (30, 70):
            painter.setPen(QPen(QColor(theme.BORDER), 1, Qt.DashLine))
            painter.drawLine(QPointF(0, y_rsi(level)), QPointF(width, y_rsi(level)))
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(QPointF(width + 4, y_rsi(level) + 4), str(level))
        if rsi is not None:
            self._polyline(painter, rsi, x_at, y_rsi, QColor(theme.ACCENT))
        self._pane_label(painter, top, "RSI 14")
        self._separator(painter, top)

        # --- MACD pane ---
        top, height = tops[3], heights[3]
        macd_line = self._data["macd"]
        macd_sig = self._data["macd_signal"]
        macd_hist = self._data["macd_hist"]
        finite = np.concatenate([macd_line, macd_sig, macd_hist])
        finite = finite[np.isfinite(finite)]
        if finite.size:
            mmax = max(abs(finite.min()), abs(finite.max())) or 1.0

            def y_macd(v):
                return top + height / 2 - (v / mmax) * (height / 2 - 6)

            painter.setPen(QPen(QColor(theme.BORDER), 1))
            painter.drawLine(QPointF(0, y_macd(0)), QPointF(width, y_macd(0)))
            for i in range(n):
                v = macd_hist[i]
                if not math.isfinite(v):
                    continue
                color = QColor(theme.GREEN if v >= 0 else theme.RED)
                color.setAlpha(130)
                y0, y1 = sorted((y_macd(0), y_macd(v)))
                painter.fillRect(QRectF(x_at(i) - half, y0, half * 2, max(1.0, y1 - y0)), color)
            self._polyline(painter, macd_line, x_at, y_macd, QColor(MACD_COLOR))
            self._polyline(painter, macd_sig, x_at, y_macd, QColor(MACD_SIGNAL_COLOR))
        self._pane_label(painter, top, "MACD 12,26,9")
        self._separator(painter, top)

        # --- crosshair ---
        if self._hover_x is not None and 0 <= self._hover_x <= width:
            i = int(min(n - 1, max(0, self._hover_x / step)))
            x = x_at(i)
            painter.setPen(QPen(QColor(theme.MUTED), 1, Qt.DashLine))
            painter.drawLine(QPointF(x, 0), QPointF(x, self.height()))
            ts = bars.index[i]
            stamp = ts.strftime("%b %d %H:%M") if self._data["timeframe"] in ("1D", "5D") \
                else ts.strftime("%b %d, %Y")
            text = (f"{stamp}   O {opens[i]:.2f}  H {highs[i]:.2f}  "
                    f"L {lows[i]:.2f}  C {closes[i]:.2f}  V {volumes[i]:,.0f}")
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(QRectF(0, 2, self.width() - 6, 16), Qt.AlignRight, text)

    def _polyline(self, painter, values, x_at, y_at, color):
        painter.setPen(QPen(color, 1.4))
        prev = None
        for i, v in enumerate(values):
            if not math.isfinite(v):
                prev = None
                continue
            point = QPointF(x_at(i), y_at(v))
            if prev is not None:
                painter.drawLine(prev, point)
            prev = point

    def _grid(self, painter, top, height, lo, hi, y_at, money=False):
        for frac in (0.25, 0.5, 0.75):
            v = lo + (hi - lo) * frac
            painter.setPen(QPen(QColor(theme.BORDER), 1, Qt.DotLine))
            painter.drawLine(QPointF(0, y_at(v)), QPointF(self.width() - self.AXIS_W, y_at(v)))
            painter.setPen(QColor(theme.MUTED))
            label = f"{v:,.2f}" if money else f"{v:.0f}"
            painter.drawText(QPointF(self.width() - self.AXIS_W + 4, y_at(v) + 4), label)

    def _pane_label(self, painter, top, text):
        painter.setPen(QColor(theme.MUTED))
        painter.drawText(QPointF(8, top + 14), text)

    def _separator(self, painter, top):
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.drawLine(QPointF(0, top), QPointF(self.width(), top))


class PreviewChart(QWidget):
    """Header (symbol, price, change) + timeframe pills + the canvas."""

    timeframeChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timeframe = "6M"

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        header = QHBoxLayout()
        self.symbol_label = QLabel("—")
        self.symbol_label.setStyleSheet("font-size: 15px; font-weight: 700; background: transparent;")
        header.addWidget(self.symbol_label)
        self.price_label = QLabel("")
        self.price_label.setStyleSheet("font-size: 14px; font-weight: 600; background: transparent;")
        header.addWidget(self.price_label)
        header.addStretch()
        root.addLayout(header)

        pills = QHBoxLayout()
        pills.setSpacing(2)
        self._tf_buttons = {}
        for tf in TIMEFRAMES:
            btn = QPushButton(tf)
            btn.setCheckable(True)
            btn.setProperty("subtle", True)
            btn.setChecked(tf == self._timeframe)
            btn.clicked.connect(lambda _=False, t=tf: self._pick_timeframe(t))
            self._tf_buttons[tf] = btn
            pills.addWidget(btn)
        pills.addStretch()
        root.addLayout(pills)

        self.canvas = _Canvas()
        root.addWidget(self.canvas, stretch=1)

    @property
    def timeframe(self) -> str:
        return self._timeframe

    def _pick_timeframe(self, tf: str):
        self._timeframe = tf
        for name, btn in self._tf_buttons.items():
            btn.setChecked(name == tf)
        self.timeframeChanged.emit(tf)

    def set_loading(self, symbol: str):
        self.symbol_label.setText(symbol)
        self.price_label.setText("")
        self.canvas.set_payload(None, f"Loading {symbol}…")

    def set_error(self, symbol: str, message: str):
        self.symbol_label.setText(symbol)
        self.price_label.setText("")
        self.canvas.set_payload(None, f"Couldn't load {symbol}: {message}")

    def set_data(self, payload: dict):
        if not payload:
            self.canvas.set_payload(None, "No data for this symbol")
            return
        self.symbol_label.setText(payload["symbol"])
        change = payload.get("change_pct")
        if change is not None and math.isfinite(change):
            color = theme.GREEN if change >= 0 else theme.RED
            self.price_label.setText(
                f"${payload['price']:,.2f}  "
                f"<span style='color:{color}'>{change:+.2f}% ({payload['timeframe']})</span>")
        else:
            self.price_label.setText(f"${payload['price']:,.2f}")
        self.canvas.set_payload(payload)
