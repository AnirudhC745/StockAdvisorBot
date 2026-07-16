"""Results table for the Screener tab: column specs + a DataFrame-backed model.

The model is deliberately dumb: the tab hands it an already-filtered, already-
sorted DataFrame and it just renders. Formatting/coloring lives in the column
specs so adding a column is one line. Qt's view handles resize/reorder; the
tab owns hide/show and sorting state (multi-column, shift-click).
"""

import math
import time
from dataclasses import dataclass

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor

from app.ui import theme

_NA = "—"


def fmt_compact(value, prefix="") -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return _NA
    value = float(value)
    for cutoff, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= cutoff:
            return f"{prefix}{value / cutoff:,.2f}{suffix}"
    return f"{prefix}{value:,.0f}"


def _fmt_price(v):
    return _NA if v is None or not math.isfinite(v) else f"${v:,.2f}"


def _fmt_pct(v):
    return _NA if v is None or not math.isfinite(v) else f"{v:+.2f}%"


def _fmt_num(v, decimals=2):
    return _NA if v is None or not math.isfinite(v) else f"{v:,.{decimals}f}"


def _fmt_text(v):
    return _NA if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def _fmt_time(v):
    if v is None or not math.isfinite(v):
        return _NA
    return time.strftime("%H:%M", time.localtime(v))


def _sign_color(v):
    if v is None or not math.isfinite(v):
        return None
    return theme.GREEN if v > 0 else (theme.RED if v < 0 else None)


def _signal_color(v):
    return {"BUY": theme.GREEN, "SELL": theme.RED}.get(v)


def _score_color(v):
    if v is None or not math.isfinite(v):
        return None
    return theme.GREEN if v >= 70 else (theme.RED if v <= 30 else None)


def _rsi_color(v):
    if v is None or not math.isfinite(v):
        return None
    return theme.RED if v >= 70 else (theme.GREEN if v <= 30 else None)


@dataclass(frozen=True)
class ColumnSpec:
    key: str          # snapshot column
    header: str
    fmt: object       # callable value -> str
    numeric: bool = True   # right-align + numeric sort
    color: object = None   # optional callable value -> hex color | None
    tooltip: str = ""
    width: int = 0         # initial width, 0 = default


COLUMNS: list[ColumnSpec] = [
    ColumnSpec("symbol", "Ticker", _fmt_text, numeric=False, width=64),
    ColumnSpec("name", "Company", _fmt_text, numeric=False, width=170),
    ColumnSpec("price", "Price", _fmt_price),
    ColumnSpec("change_pct", "Day %", _fmt_pct, color=_sign_color),
    ColumnSpec("volume", "Volume", fmt_compact),
    ColumnSpec("rel_volume", "Rel Vol", lambda v: _fmt_num(v) + ("x" if _fmt_num(v) != _NA else ""),
               tooltip="Today's volume vs 3-month average"),
    ColumnSpec("market_cap", "Mkt Cap", lambda v: fmt_compact(v, "$")),
    ColumnSpec("sector", "Sector", _fmt_text, numeric=False, width=110),
    ColumnSpec("industry", "Industry", _fmt_text, numeric=False, width=150),
    ColumnSpec("rsi14", "RSI", lambda v: _fmt_num(v, 1), color=_rsi_color),
    ColumnSpec("atr_pct", "ATR %", lambda v: _fmt_num(v, 2)),
    ColumnSpec("macd_hist", "MACD", lambda v: _fmt_num(v, 2), color=_sign_color,
               tooltip="MACD histogram (12,26,9)"),
    ColumnSpec("price_vs_ema20_pct", "EMA20 Δ", _fmt_pct, color=_sign_color,
               tooltip="Price distance from EMA 20"),
    ColumnSpec("price_vs_ema50_pct", "EMA50 Δ", _fmt_pct, color=_sign_color,
               tooltip="Price distance from EMA 50"),
    ColumnSpec("price_vs_ema200_pct", "EMA200 Δ", _fmt_pct, color=_sign_color,
               tooltip="Price distance from EMA 200"),
    ColumnSpec("from_high_52w_pct", "52W High", _fmt_pct,
               tooltip="Distance from 52-week high"),
    ColumnSpec("from_low_52w_pct", "52W Low", _fmt_pct,
               tooltip="Distance above 52-week low"),
    ColumnSpec("signal", "Signal", _fmt_text, numeric=False, color=_signal_color,
               tooltip="Composite technical read (score ≥70 BUY, ≤30 SELL)"),
    ColumnSpec("score", "Score", lambda v: _fmt_num(v, 0), color=_score_color,
               tooltip="Deterministic 0-100 technical score"),
    ColumnSpec("intel_score", "Intel", lambda v: _fmt_num(v, 0), color=_score_color,
               tooltip="Multi-pillar intelligence score (technical, structure, "
                       "trend/RS, volume, patterns) — cross-sectional, 50 = "
                       "market median. Select a row for the WHY below the table."),
    ColumnSpec("recommendation", "Analysts", _fmt_text, numeric=False,
               tooltip="Yahoo analyst consensus (needs company data)"),
    ColumnSpec("news_count", "News 7d", lambda v: _fmt_num(v, 0),
               tooltip="News-engine signals recorded for this symbol in the "
                       "last 7 days (from your News/Discover scans)"),
    ColumnSpec("last_updated", "Updated", _fmt_time, numeric=False),
]

COLUMN_KEYS = [c.key for c in COLUMNS]
SEARCH_COLUMNS = ["symbol", "name", "sector", "industry"]


class SnapshotModel(QAbstractTableModel):
    """Renders one already-prepared DataFrame; no filtering/sorting logic."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frame = pd.DataFrame(columns=COLUMN_KEYS)
        self._cells: list[list] = []   # column-major raw values

    def set_frame(self, frame: pd.DataFrame):
        self.beginResetModel()
        self._frame = frame
        # Pull raw python values once; .iloc per-cell in data() is far too
        # slow when the view asks for thousands of cells during scrolling.
        self._cells = [
            (frame[spec.key].tolist() if spec.key in frame.columns
             else [None] * len(frame))
            for spec in COLUMNS
        ]
        self.endResetModel()

    def frame(self) -> pd.DataFrame:
        return self._frame

    def symbol_at(self, row: int) -> str | None:
        if 0 <= row < len(self._frame):
            return self._cells[0][row]
        return None

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._frame)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation != Qt.Horizontal:
            return None
        spec = COLUMNS[section]
        if role == Qt.DisplayRole:
            return spec.header
        if role == Qt.ToolTipRole:
            return spec.tooltip or spec.header
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self._cells[index.column()][index.row()]
        spec = COLUMNS[index.column()]
        if role == Qt.DisplayRole:
            try:
                return spec.fmt(value)
            except (TypeError, ValueError):
                return _NA
        if role == Qt.ForegroundRole and spec.color is not None:
            color = spec.color(value)
            return QColor(color) if color else None
        if role == Qt.TextAlignmentRole:
            return (Qt.AlignRight | Qt.AlignVCenter) if spec.numeric \
                else (Qt.AlignLeft | Qt.AlignVCenter)
        return None
