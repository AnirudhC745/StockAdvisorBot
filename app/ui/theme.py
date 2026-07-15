"""App-wide look and feel: sleek near-black dark mode with green/red accents."""

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QTabBar, QTabWidget

# The actual system font macOS uses in its own native UI (San Francisco),
# referenced by its real internal family name rather than a generic fallback.
# Resolved lazily in apply_theme() since QFontDatabase needs a live QApplication.
_SYSTEM_FONT = ".AppleSystemUIFont"
FONT_FAMILY = "Helvetica Neue"
FONT_STACK = f'"{FONT_FAMILY}", "Avenir Next", sans-serif'

# Palette — trading-app dark mode: near-black base, green = go/primary, red = stop/danger
BG = "#0c0e12"           # window background (near-black)
SURFACE = "#14171e"      # cards, tables, inputs
SURFACE_2 = "#1b1f28"    # hover / selected surfaces
BORDER = "#262b36"
TEXT = "#e6e9ef"
MUTED = "#8b93a3"
GREEN = "#22c55e"
GREEN_HOVER = "#3ddb70"
GREEN_PRESSED = "#1aa64d"
GREEN_TINT = "rgba(34, 197, 94, 0.12)"
RED = "#ef4444"
RED_TINT = "rgba(239, 68, 68, 0.12)"

# Aliases used across the app
ACCENT = GREEN
BUY = GREEN
SELL = RED

# ---- Chart indicator palette ----------------------------------------------
# One hue per indicator/series, chosen to stay distinct and legible on the
# near-black chart background. Centralized here (rather than scattered as
# per-file constants) so the Charts tab and Screener preview stay consistent
# and new indicators pull from one source of truth.
INDICATOR_COLORS = {
    "sma": "#60a5fa",            # blue
    "ema": "#f59e0b",            # amber
    "wma": "#f97316",            # orange
    "vwap": "#22d3ee",           # cyan
    "bollinger": "#a855f7",      # purple
    "keltner": "#ec4899",        # pink
    "donchian": "#14b8a6",       # teal
    "ichimoku_tenkan": "#3b82f6",
    "ichimoku_kijun": "#ef4444",
    "ichimoku_cloud": "#8b5cf6",
    "rsi": "#22c55e",
    "macd": "#3b82f6",
    "macd_signal": "#f59e0b",
    "macd_hist": "#8b93a3",
    "atr": "#eab308",
    "adx": "#a855f7",
    "cci": "#06b6d4",
    "williams_r": "#f472b6",
    "stoch_k": "#3b82f6",
    "stoch_d": "#f59e0b",
    "obv": "#60a5fa",
    "custom": "#84cc16",         # default for user-defined indicators
}

# Distinct-hue cycle for series that need several colors at once (e.g. a
# handful of moving averages toggled together). Assigned round-robin.
INDICATOR_CYCLE = [
    "#60a5fa", "#f59e0b", "#a855f7", "#22d3ee", "#ec4899",
    "#14b8a6", "#84cc16", "#f472b6", "#eab308", "#8b5cf6",
]


def _build_stylesheet() -> str:
    return f"""
* {{
    font-family: {FONT_STACK};
    font-size: 13px;
    color: {TEXT};
}}

QMainWindow, QWidget {{
    background-color: {BG};
}}

QLabel, QCheckBox {{
    background: transparent;
}}

/* ---------- Tabs: segmented pills ---------- */
QTabWidget::pane {{
    border: none;
    top: 8px;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 8px 20px;
    margin-right: 4px;
    border-radius: 10px;
    font-weight: 600;
}}
QTabBar::tab:last {{
    margin-right: 0;
}}
QTabBar::tab:hover {{
    background: {SURFACE};
    color: {TEXT};
}}
QTabBar::tab:selected {{
    background: {GREEN_TINT};
    color: {GREEN};
}}

/* ---------- Buttons ---------- */
QPushButton {{
    background-color: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 8px 18px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {BORDER};
}}
QPushButton:pressed {{
    background-color: {SURFACE};
}}
QPushButton[primary="true"] {{
    background-color: {GREEN};
    border: none;
    color: #06130a;
}}
QPushButton[primary="true"]:hover {{
    background-color: {GREEN_HOVER};
}}
QPushButton[primary="true"]:pressed {{
    background-color: {GREEN_PRESSED};
}}
QPushButton[danger="true"] {{
    background-color: transparent;
    border: 1px solid rgba(239, 68, 68, 0.45);
    color: {RED};
}}
QPushButton[danger="true"]:hover {{
    background-color: {RED_TINT};
}}

/* ---------- Inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 7px 12px;
    selection-background-color: {GREEN};
    selection-color: #06130a;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {GREEN};
    background-color: {SURFACE_2};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 18px;
    background: transparent;
    border: none;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    width: 8px; height: 8px;
}}

/* ---------- Combo boxes ---------- */
QComboBox {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 7px 12px;
    min-height: 18px;
}}
QComboBox:focus, QComboBox:on {{
    border: 1px solid {GREEN};
    background-color: {SURFACE_2};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    selection-background-color: {GREEN_TINT};
    selection-color: {GREEN};
    outline: none;
}}

QCheckBox {{
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 6px;
    border: 1px solid {BORDER};
    background: {SURFACE};
}}
QCheckBox::indicator:hover {{
    border: 1px solid {GREEN};
}}
QCheckBox::indicator:checked {{
    background: {GREEN};
    border: 1px solid {GREEN};
}}

/* ---------- Tables & lists ---------- */
QTableWidget, QListWidget {{
    background-color: {SURFACE};
    alternate-background-color: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 12px;
    gridline-color: transparent;
    padding: 6px;
}}
QTableWidget::item, QListWidget::item {{
    padding: 7px;
    border: none;
    border-radius: 6px;
}}
QTableWidget::item:selected, QListWidget::item:selected {{
    background: {GREEN_TINT};
    color: {TEXT};
}}
QHeaderView::section {{
    background-color: transparent;
    color: {MUTED};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 8px 6px;
    font-weight: 700;
}}
QTableCornerButton::section {{
    background: transparent;
    border: none;
}}

/* ---------- Chart cards (Charts tab) ---------- */
QFrame#chartCard {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#chartCard:hover {{
    border: 1px solid {GREEN};
}}

/* Any checkable QPushButton (line/candles + timeframe toggles) when checked.
   There's only one objectName ("toggleBtn") shared by many buttons, so this
   targets the checkable state generally instead of by objectName. */
QPushButton:checked {{
    background-color: {GREEN_TINT};
    border: 1px solid {GREEN};
    color: {GREEN};
}}

/* Secondary controls that shouldn't visually compete with primary toggles
   (e.g. the trackpad-gestures switch) -- small, borderless at rest, only
   picks up color once actually toggled on. */
QPushButton[subtle="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
    color: {MUTED};
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 500;
    border-radius: 8px;
}}
QPushButton[subtle="true"]:hover {{
    background-color: {SURFACE_2};
    color: {TEXT};
}}
QPushButton[subtle="true"]:checked {{
    background-color: {GREEN_TINT};
    border: 1px solid {GREEN};
    color: {GREEN};
}}

/* ---------- Group boxes as cards ---------- */
QGroupBox {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 12px;
    margin-top: 14px;
    padding: 14px;
    padding-top: 24px;
    font-weight: 700;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 14px;
    top: 4px;
    color: {TEXT};
}}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {MUTED};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER};
    border-radius: 5px;
    min-width: 30px;
}}

QMessageBox, QDialog {{
    background-color: {BG};
}}

QToolTip {{
    background-color: {SURFACE_2};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px;
    border-radius: 6px;
}}
"""


class EvenTabBar(QTabBar):
    """A QTabBar whose tabs each claim an equal 1/N share of the full width, so
    the top-level nav fills the window and re-centers as it's resized.

    Qt disables QTabBar.setExpanding() as soon as the tabs are styled via a
    stylesheet, so we size the tabs ourselves. Widths are driven off the parent
    QTabWidget's width, not the bar's own width: the bar's width is the *sum* of
    the tab hints, so keying off it is a feedback loop that settles at the
    natural (clumped) width. Cache invalidation on resize is handled by
    EvenTabWidget, which owns this bar.
    """

    def tabSizeHint(self, index):
        hint = super().tabSizeHint(index)
        count = max(1, self.count())
        parent = self.parentWidget()
        total = parent.width() if parent is not None else self.width()
        # Distribute any rounding remainder to the last tab so the row of tabs
        # spans the full width exactly rather than leaving a few px gap.
        base = total // count
        width = base + (total - base * count if index == count - 1 else 0)
        return QSize(max(width, hint.width()), hint.height())


class EvenTabWidget(QTabWidget):
    """QTabWidget wired to an EvenTabBar whose tabs stretch to fill the width.

    The bar caches its tab layout, and QTabWidget positions the bar using that
    cache *before* the bar's own resizeEvent runs — so invalidating from the bar
    lags one resize behind. Busting the cache here, before super().resizeEvent()
    re-lays-out the children, makes the fill exact on every resize with no lag.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTabBar(EvenTabBar())

    def resizeEvent(self, event):
        bar = self.tabBar()
        # setElideMode() calls the bar's private refresh(), dropping its cached
        # tab sizes so tabSizeHint() is re-queried against the new width below.
        bar.setElideMode(bar.elideMode())
        super().resizeEvent(event)


def apply_theme(app: QApplication) -> None:
    global FONT_FAMILY, FONT_STACK

    app.setStyle("Fusion")

    if _SYSTEM_FONT in QFontDatabase.families():
        FONT_FAMILY = _SYSTEM_FONT
        FONT_STACK = f'"{FONT_FAMILY}", "Helvetica Neue", "Avenir Next", sans-serif'

    default_font = QFont(FONT_FAMILY)
    default_font.setPointSize(13)
    app.setFont(default_font)

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BG))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(SURFACE))
    palette.setColor(QPalette.AlternateBase, QColor(SURFACE_2))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(SURFACE_2))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor(GREEN))
    palette.setColor(QPalette.HighlightedText, QColor("#06130a"))
    palette.setColor(QPalette.PlaceholderText, QColor(MUTED))
    app.setPalette(palette)

    app.setStyleSheet(_build_stylesheet())


def hint_label_style() -> str:
    return f"color: {MUTED}; font-size: 12px; font-weight: 400; background: transparent;"


def title_label_style() -> str:
    return "font-size: 16px; font-weight: 700; background: transparent;"
