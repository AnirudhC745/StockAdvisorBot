"""Screener tab: Finviz-style scanning of the whole US listed universe.

Layout: filter panel (left) | quick stats + results table (center) | chart
preview (right). All data work happens off the GUI thread:

  ScanWorker    -- full universe scan (bars download + indicators), cancellable
  EnrichWorker  -- company profiles (sector, cap, fundamentals), incremental
  PreviewWorker -- chart preview fetch for the selected row

Filtering itself is vectorized pandas over the in-memory snapshot (a few ms
for ~6k rows), debounced so dragging through filter options stays fluid.
"""

import logging
import math
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from PySide6.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QLocale,
    QPoint,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QDoubleValidator,
    QGuiApplication,
    QKeySequence,
    QShortcut,
    QStandardItem,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.screener import filters as flt
from app.screener import presets, scanner
from app.screener.providers import PROFILE_FIELDS
from app.storage import load_state, save_state
from app.ui import theme
from app.ui.screener_chart import PreviewChart, prepare_preview
from app.ui.screener_table import COLUMNS, SEARCH_COLUMNS, SnapshotModel, fmt_compact

log = logging.getLogger(__name__)

MAX_SORT_KEYS = 3

# Live (day-trading) auto-refresh of the currently-passing rows. A full
# universe rescan is far too heavy to run on a timer, so live mode re-scans
# only the visible/passing set (capped), on a short cadence, with a short
# cache-trust window so those symbols actually re-download.
LIVE_INTERVAL_MS = 30_000
LIVE_FRESH_SECONDS = 30
LIVE_MAX_SYMBOLS = 300


# --------------------------------------------------------------------------
# Workers
# --------------------------------------------------------------------------

class ScanWorker(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(object)          # snapshot DataFrame
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            table = scanner.scan(
                progress_cb=lambda d, t, m: self.progress.emit(d, t, m),
                cancel_cb=lambda: self._cancel,
            )
            self.finished_ok.emit(table)
        except scanner.ScanCancelled:
            self.failed.emit("Scan cancelled")
        except Exception as exc:
            log.exception("Universe scan failed")
            self.failed.emit(str(exc))


class LiveRefreshWorker(QThread):
    """Re-scans a targeted subset (the currently-passing rows) with a short
    freshness window, so live mode only pays for what the user is watching.
    Does not persist over the full on-disk snapshot."""

    finished_ok = Signal(object)          # mini snapshot DataFrame
    failed = Signal(str)

    def __init__(self, symbols: list[dict], parent=None):
        super().__init__(parent)
        self._symbols = symbols
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            table = scanner.scan(
                symbols=self._symbols,
                fresh_seconds=LIVE_FRESH_SECONDS,
                persist=False,
                cancel_cb=lambda: self._cancel,
            )
            self.finished_ok.emit(table)
        except scanner.ScanCancelled:
            self.failed.emit("cancelled")
        except Exception as exc:
            log.exception("Live refresh failed")
            self.failed.emit(str(exc))


class IntelScoreWorker(QThread):
    """Runs a full intel sweep (all pillar engines + composite scoring) over
    the CACHED bar store. Network use is near zero: bars/profiles/news come
    from existing caches; only earnings, options chains, and insider filings
    fetch — watchlist symbols only, behind TTL disk caches (second run same
    day = 0 calls). Emits per-symbol scores, cards, and the report summary."""

    finished_ok = Signal(object, object, str)   # scores: {sym: float}, cards: {sym: ScoreCard}, summary
    failed = Signal(str)

    def __init__(self, symbols: list[str], sectors: dict, parent=None):
        super().__init__(parent)
        self._symbols = symbols
        self._sectors = sectors
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            from app.intel.core.config import load_config
            from app.intel.data.pit import PointInTimeStore
            from app.intel.orchestration.sweep import SweepCancelled, UniverseSweep
            from app.screener import store as screener_store
            from app.storage import APP_SUPPORT_DIR

            bars: dict = {}
            bench = None
            wanted = set(self._symbols) | {"SPY"}
            for sid, members in screener_store.group_by_shard(sorted(wanted)).items():
                if self._cancel:
                    return
                shard = screener_store.load_shard(sid)
                for symbol in members:
                    frame = shard["bars"].get(symbol)
                    if frame is None or frame.empty:
                        continue
                    if symbol == "SPY":
                        bench = frame["Close"]
                    else:
                        bars[symbol] = frame
            if not bars:
                self.failed.emit("No cached bars — run Scan Universe first.")
                return

            # News pillar payload from the app's own scan history — free,
            # zero network; watchlist = the honestly-covered set.
            import pandas as _pd
            from app.intel.features.news import signals_from_history
            from app.storage import load_state as _load_state
            state = _load_state()
            news_payload = signals_from_history(state, _pd.Timestamp.now())

            # Fundamentals from the enrichment worker's own profile cache —
            # free; staleness-gated (fossil ratios are not coverage).
            from app.intel.features.fundamentals import profiles_payload
            fundamentals_payload = profiles_payload(
                screener_store.load_profiles(), list(bars))

            # Earnings calendar/surprises: WATCHLIST ONLY, 24h TTL cache,
            # budget-capped — a handful of quick calls once per day.
            from app.intel.data.cache import TTLCache
            from app.intel.data.providers.budget import RateBudget
            from app.intel.features.earnings import fetch_earnings_payload
            from app.screener.providers import get_provider
            from app.storage import watchlist_symbols
            plan = [s for s in watchlist_symbols(state) if s in bars]
            raw_cache = TTLCache(root=APP_SUPPORT_DIR / "intel" / "raw-cache")
            earnings_payload, _unfetched = fetch_earnings_payload(
                plan, get_provider(),
                cache=raw_cache,
                budget=RateBudget(calls_per_minute=30),
                cancel=lambda: self._cancel)

            # Options chains (yfinance) + insider filings (Finnhub, only if
            # keyed): same watchlist-only plan, same TTL-cache/budget shape.
            from app.intel.core.types import Capability
            from app.intel.features.insider import fetch_insider_payload
            from app.intel.features.options import fetch_options_payload
            options_payload, _ = fetch_options_payload(
                plan, get_provider(), cache=raw_cache,
                budget=RateBudget(calls_per_minute=30),
                cancel=lambda: self._cancel)
            insider_payload: dict = {}
            from app.intel.data.providers.finnhub_provider import FinnhubProvider
            finnhub = FinnhubProvider(api_key=state.get("finnhub_api_key", ""))
            if Capability.INSIDER in finnhub.capabilities():
                insider_payload, _ = fetch_insider_payload(
                    plan, finnhub, cache=raw_cache,
                    budget=RateBudget(calls_per_minute=30),
                    cancel=lambda: self._cancel)

            # Macro pillar: one batched sector-ETF bars call, 12h TTL —
            # breadth/regime cost nothing (computed from bars in hand).
            from app.intel.features.macro import fetch_sector_etf_payload
            sector_etf_payload = fetch_sector_etf_payload(
                get_provider(), cache=raw_cache)

            # Meta-model: newest artifact scores every sweep in SHADOW
            # (persisted beside rule scores); user-facing totals blend only
            # when scoring.ml_blend_weight is raised above 0 in intel.toml.
            ml_model = None
            try:
                from app.intel.scoring.ml.model import load_model
                ml_model = load_model(APP_SUPPORT_DIR / "intel")
            except FileNotFoundError:
                pass                       # no artifact trained yet — rules only
            except Exception:  # noqa: BLE001 — a bad artifact never blocks scoring
                log.exception("meta-model artifact failed to load")

            sweep = UniverseSweep(
                load_config(),
                pit=PointInTimeStore(APP_SUPPORT_DIR / "intel"),
                ml_model=ml_model)
            _features, cards, report = sweep.run(
                bars, benchmark_close=bench, sector_by_symbol=self._sectors,
                news_signals=news_payload,
                fundamentals=fundamentals_payload, earnings=earnings_payload,
                insider=insider_payload or None, options=options_payload or None,
                sector_etf_close=sector_etf_payload or None,
                cancel=lambda: self._cancel)
            scores = {c.symbol: c.total for c in cards}
            self.finished_ok.emit(scores, {c.symbol: c for c in cards},
                                  report.summary())
        except SweepCancelled:
            pass
        except Exception as exc:  # noqa: BLE001
            log.exception("Intel scoring failed")
            self.failed.emit(str(exc))


class EnrichWorker(QThread):
    """Fills company profiles for `symbols` (already prioritized by caller)."""

    progress = Signal(int, int, str)
    profiles_ready = Signal(object)       # full profiles dict

    def __init__(self, symbols: list[str], parent=None):
        super().__init__(parent)
        self._symbols = symbols
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            profiles = scanner.enrich_profiles(
                self._symbols,
                progress_cb=lambda d, t, m: self.progress.emit(d, t, m),
                cancel_cb=lambda: self._cancel,
            )
            self.profiles_ready.emit(profiles)
        except Exception:
            log.exception("Profile enrichment failed")


class PreviewWorker(QThread):
    ready = Signal(int, object)           # generation, payload dict
    failed = Signal(int, str, str)        # generation, symbol, message

    def __init__(self, generation: int, symbol: str, timeframe: str, parent=None):
        super().__init__(parent)
        self._generation = generation
        self._symbol = symbol
        self._timeframe = timeframe

    def run(self):
        try:
            payload = prepare_preview(self._symbol, self._timeframe)
            self.ready.emit(self._generation, payload)
        except Exception as exc:
            self.failed.emit(self._generation, self._symbol, str(exc))


# --------------------------------------------------------------------------
# Filter widgets
# --------------------------------------------------------------------------

class WideDropdown(QComboBox):
    """QComboBox whose popup grows to fit its longest item, so long preset
    labels ("Micro ($50M-$300M)") stay readable even when the closed combo
    is squeezed by a narrow panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Size the closed combo from a short content length, not the widest
        # item, so one long label can't force the panel to scroll sideways.
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(8)
        # Don't steal the scroll wheel while the user scrolls the filter
        # panel — only react to the wheel once deliberately focused.
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, event):
        if not self.hasFocus():
            event.ignore()
            return
        super().wheelEvent(event)

    def showPopup(self):
        view = self.view()
        width = max(self.width(), view.sizeHintForColumn(0)
                    + view.verticalScrollBar().sizeHint().width() + 16)
        view.setMinimumWidth(width)
        super().showPopup()


class MultiSelectCombo(WideDropdown):
    """Dropdown with checkable items for categorical filters (sector,
    industry, …): tick any number of values, the popup stays open while
    ticking, and the closed combo summarizes ("Any", "Technology",
    "3 selected"). Empty selection means Any."""

    selectionChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        edit = self.lineEdit()
        edit.setReadOnly(True)
        edit.setStyleSheet("background: transparent; border: none; padding: 0;")
        edit.installEventFilter(self)
        self.view().viewport().installEventFilter(self)
        self.activated.connect(self._on_activated)
        # Values requested via set_checked() before their items exist (saved
        # filters restore before the first snapshot fills the choice lists);
        # applied — and removed from here — once set_choices() delivers them.
        self._pending: set[str] = set()
        self._update_text()

    def wheelEvent(self, event):
        # The wheel would step currentIndex and clobber the summary text;
        # checked items are the real state, so ignore it entirely.
        event.ignore()

    def eventFilter(self, obj, event):
        # Read-only line edits swallow clicks, so reopen the popup ourselves.
        if obj is self.lineEdit() and event.type() == QEvent.MouseButtonPress:
            self.showPopup()
            return True
        # Toggle on click but keep the popup open for multi-ticking.
        if obj is self.view().viewport() and event.type() == QEvent.MouseButtonRelease:
            index = self.view().indexAt(event.position().toPoint())
            if index.isValid():
                self._toggle(index.row())
            return True
        return super().eventFilter(obj, event)

    def _on_activated(self, row: int):
        # Keyboard path (Enter on a highlighted item); mouse clicks are
        # swallowed by the event filter and never get here.
        self._toggle(row)
        QTimer.singleShot(0, self._update_text)

    def _toggle(self, row: int):
        item = self.model().item(row)
        if item is None:
            return
        checked = item.checkState() != Qt.Checked
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        # A manual toggle is an authoritative choice: don't let a stale
        # pending value from a prior restore re-tick this item later.
        self._pending.discard(item.text())
        self._update_text()
        self.selectionChanged.emit()

    def set_choices(self, values: list[str]):
        """Rebuild the item list, keeping still-valid ticks and applying any
        values that were requested before their items existed."""
        checked = set(self.checked_values()) | self._pending
        model = self.model()
        self.blockSignals(True)
        model.clear()
        for value in values:
            item = QStandardItem(str(value))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            item.setData(Qt.Checked if str(value) in checked else Qt.Unchecked,
                         Qt.CheckStateRole)
            model.appendRow(item)
        # Keep only still-unfulfilled requests pending (the column may fill in
        # a later enrichment pass); drop the ones we just satisfied.
        present = {str(v) for v in values}
        self._pending = {v for v in self._pending if v not in present}
        self.blockSignals(False)
        self._update_text()

    def checked_values(self) -> list[str]:
        model = self.model()
        return [model.item(i).text() for i in range(model.rowCount())
                if model.item(i).checkState() == Qt.Checked]

    def _effective_values(self) -> list[str]:
        """Ticked items plus not-yet-materialized pending requests, so a
        restored selection survives round-tripping before its data loads."""
        values = self.checked_values()
        seen = set(values)
        return values + [v for v in sorted(self._pending) if v not in seen]

    def set_checked(self, values: list[str]):
        wanted = {str(v) for v in values}
        model = self.model()
        self.blockSignals(True)
        for i in range(model.rowCount()):
            item = model.item(i)
            item.setCheckState(Qt.Checked if item.text() in wanted else Qt.Unchecked)
        present = {model.item(i).text() for i in range(model.rowCount())}
        # Remember requests we couldn't honor yet; forget any prior ones.
        self._pending = wanted - present
        self.blockSignals(False)
        self._update_text()

    def _update_text(self):
        values = self._effective_values()
        if not values:
            text = "Any"
        elif len(values) == 1:
            text = values[0]
        else:
            text = f"{len(values)} selected"
        self.lineEdit().setText(text)
        self.setToolTip(", ".join(values))


class CollapsibleBox(QFrame):
    """Card-style category section with a click-to-fold header and an
    "N active" badge, so the long filter list can be skimmed and folded."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("filterCard")
        self.setStyleSheet(
            f"QFrame#filterCard {{ background-color: {theme.SURFACE}; "
            f"border: 1px solid {theme.BORDER}; border-radius: 12px; }}")
        self._collapsed = False
        self._search_open = False

        col = QVBoxLayout(self)
        col.setContentsMargins(10, 8, 10, 10)
        col.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(6)
        self.header_btn = QToolButton()
        self.header_btn.setText(title.replace("&", "&&"))   # & is a mnemonic in Qt
        self.header_btn.setCheckable(True)
        self.header_btn.setChecked(True)
        self.header_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header_btn.setArrowType(Qt.DownArrow)
        self.header_btn.setCursor(Qt.PointingHandCursor)
        self.header_btn.setStyleSheet(
            "QToolButton { border: none; background: transparent; "
            "font-weight: 700; padding: 0; }")
        self.header_btn.toggled.connect(self._on_toggled)
        head.addWidget(self.header_btn)
        head.addStretch()
        self.badge = QLabel("")
        self.badge.setStyleSheet(f"color: {theme.GREEN}; font-size: 11px; "
                                 "font-weight: 600; background: transparent;")
        head.addWidget(self.badge)
        col.addLayout(head)

        self.body = QWidget()
        self.body_col = QVBoxLayout(self.body)
        self.body_col.setContentsMargins(0, 0, 0, 0)
        self.body_col.setSpacing(8)
        col.addWidget(self.body)

    def add_row(self, widget: QWidget):
        self.body_col.addWidget(widget)

    def _on_toggled(self, expanded: bool):
        self._collapsed = not expanded
        self._sync()

    def set_collapsed(self, collapsed: bool):
        self.header_btn.setChecked(not collapsed)

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_search_open(self, force: bool):
        """While a filter search is active, matching sections open temporarily
        without touching the user's fold choice."""
        self._search_open = force
        self._sync()

    def _sync(self):
        visible = self._search_open or not self._collapsed
        self.body.setVisible(visible)
        self.header_btn.setArrowType(Qt.DownArrow if visible else Qt.RightArrow)

    def set_active_count(self, count: int):
        self.badge.setText(f"{count} active" if count else "")


class FilterRow(QWidget):
    """One filter rendered from its FilterDef, stacked vertically (name on
    top, control below, custom min/max inputs on their own line) so the
    panel never needs sideways scrolling no matter how narrow it is."""

    changed = Signal()

    def __init__(self, fdef: flt.FilterDef, parent=None):
        super().__init__(parent)
        self.fdef = fdef

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)

        head = QHBoxLayout()
        head.setSpacing(4)
        self.label = QLabel(fdef.label)
        self.label.setWordWrap(True)
        self.label.setStyleSheet(self._label_style(False))
        if fdef.description:
            self.label.setToolTip(fdef.description)
        head.addWidget(self.label)
        head.addStretch()
        self.clear_btn = QToolButton()
        self.clear_btn.setText("✕")
        self.clear_btn.setToolTip("Clear this filter")
        self.clear_btn.setCursor(Qt.PointingHandCursor)
        self.clear_btn.setStyleSheet(
            f"QToolButton {{ border: none; background: transparent; "
            f"color: {theme.MUTED}; font-size: 11px; padding: 0; }} "
            f"QToolButton:hover {{ color: {theme.RED}; }}")
        self.clear_btn.clicked.connect(self.clear)
        self.clear_btn.setVisible(False)
        head.addWidget(self.clear_btn)
        col.addLayout(head)

        self.combo = None
        self.multi = None
        if fdef.kind == "choice":
            self.multi = MultiSelectCombo()
            self.multi.selectionChanged.connect(self._emit_changed)
            col.addWidget(self.multi)
        else:
            self.combo = WideDropdown()
            self.combo.addItem("Any")
            if fdef.kind == "range":
                for range_label, _lo, _hi in fdef.ranges:
                    self.combo.addItem(range_label)
                self.combo.addItem("Custom…")
            elif fdef.kind == "flag":
                self.combo.addItems(["Yes", "No"])
            self.combo.currentIndexChanged.connect(self._on_combo)
            col.addWidget(self.combo)

        self.custom_row = None
        self.min_edit = self.max_edit = None
        if fdef.kind == "range":
            self.custom_row = QWidget()
            row = QHBoxLayout(self.custom_row)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            self.min_edit = self._bound_edit("min")
            self.max_edit = self._bound_edit("max")
            row.addWidget(self.min_edit, stretch=1)
            dash = QLabel("–")
            dash.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
            row.addWidget(dash)
            row.addWidget(self.max_edit, stretch=1)
            if fdef.unit:
                unit = QLabel(fdef.unit)
                unit.setStyleSheet(f"color: {theme.MUTED}; font-size: 11px; "
                                   "background: transparent;")
                row.addWidget(unit)
            self.custom_row.setVisible(False)
            col.addWidget(self.custom_row)

    @staticmethod
    def _label_style(active: bool) -> str:
        color = theme.GREEN if active else theme.MUTED
        return (f"color: {color}; font-size: 12px; "
                f"font-weight: {600 if active else 400}; background: transparent;")

    def _bound_edit(self, placeholder: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        validator = QDoubleValidator(-1e12, 1e12, 6, edit)
        validator.setLocale(QLocale.c())
        validator.setNotation(QDoubleValidator.StandardNotation)
        edit.setValidator(validator)
        unit = f" ({self.fdef.unit})" if self.fdef.unit else ""
        edit.setToolTip(f"Custom {placeholder}{unit} — leave empty for no bound")
        edit.textEdited.connect(lambda _t: self._emit_changed())
        return edit

    def _on_combo(self, _index):
        if self.custom_row is not None:
            custom = self.combo.currentText() == "Custom…"
            self.custom_row.setVisible(custom)
            if custom:
                self.min_edit.setFocus()
        self._emit_changed()

    def _emit_changed(self):
        self._sync_visuals()
        self.changed.emit()

    def clear(self):
        self.set_selection(None)
        self.changed.emit()

    def _sync_visuals(self):
        active = self.selection() is not None
        self.label.setStyleSheet(self._label_style(active))
        self.clear_btn.setVisible(active)

    # ---- selection <-> dict ------------------------------------------------

    def selection(self) -> dict | None:
        if self.fdef.kind == "choice":
            values = self.multi._effective_values()
            return {"kind": "choice", "values": values} if values else None
        if self.combo.currentIndex() <= 0:
            return None
        text = self.combo.currentText()
        if self.fdef.kind == "flag":
            return {"kind": "flag", "value": text == "Yes"}
        if text == "Custom…":
            lo = self._bound_value(self.min_edit)
            hi = self._bound_value(self.max_edit)
            if lo is None and hi is None:
                return None
            return {"kind": "custom", "min": lo, "max": hi}
        return {"kind": "preset", "choice": text}

    def _bound_value(self, edit: QLineEdit) -> float | None:
        text = edit.text().strip()
        if not text:
            return None
        try:
            return float(text) * self.fdef.scale
        except ValueError:
            return None

    def set_selection(self, selection: dict | None):
        if self.fdef.kind == "choice":
            values = (selection or {}).get("values") or []
            self.multi.set_checked([str(v) for v in values])
            self._sync_visuals()
            return
        self.combo.blockSignals(True)
        try:
            if not selection:
                self.combo.setCurrentIndex(0)
                if self.min_edit is not None:
                    self.min_edit.clear()
                    self.max_edit.clear()
            elif selection.get("kind") == "flag":
                self.combo.setCurrentText("Yes" if selection.get("value", True) else "No")
            elif selection.get("kind") == "preset":
                idx = self.combo.findText(selection.get("choice", ""))
                self.combo.setCurrentIndex(idx if idx > 0 else 0)
            elif selection.get("kind") == "custom":
                self.combo.setCurrentText("Custom…")
                for edit, bound in ((self.min_edit, "min"), (self.max_edit, "max")):
                    raw = selection.get(bound)
                    # Old versions persisted their spin-box "unset" sentinel
                    # (≈ ±1e9 in display units, rounding-mangled); treat any
                    # such absurd magnitude or non-finite garbage as empty.
                    if (raw is None or not math.isfinite(raw)
                            or abs(raw) >= 1e8 * self.fdef.scale):
                        edit.clear()
                    else:
                        edit.setText(f"{raw / self.fdef.scale:g}")
        finally:
            self.combo.blockSignals(False)
        if self.custom_row is not None:
            self.custom_row.setVisible(self.combo.currentText() == "Custom…")
        self._sync_visuals()

    def set_choices(self, values: list[str]):
        """Refresh a categorical filter's options, keeping the selection."""
        if self.multi is not None:
            self.multi.set_choices(values)

    def set_available(self, available: bool):
        self.setEnabled(available)
        self.setToolTip("" if available else
                        "Not available from the current data provider")


# --------------------------------------------------------------------------
# The tab
# --------------------------------------------------------------------------

class ScreenerTab(QWidget):
    openChartRequested = Signal(str)
    openNewsRequested = Signal(str)

    def __init__(self, portfolio_tab=None, parent=None):
        super().__init__(parent)
        self.portfolio_tab = portfolio_tab

        self._snapshot: pd.DataFrame | None = None
        self._sort: list[tuple[str, bool]] = [("dollar_volume", False)]
        self._scan_worker: ScanWorker | None = None
        self._enrich_worker: EnrichWorker | None = None
        self._preview_worker: PreviewWorker | None = None
        self._live_worker: LiveRefreshWorker | None = None
        self._intel_worker: IntelScoreWorker | None = None
        self._intel_cards: dict = {}
        self._preview_generation = 0
        self._pending_preview: tuple[str, str] | None = None
        self._last_enrich_refresh = 0.0

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(220)
        self._debounce.timeout.connect(self._refresh_view)

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(LIVE_INTERVAL_MS)
        self._live_timer.timeout.connect(self._tick_live)

        self._build_ui()
        self._load_persisted()

        cached, saved_at = scanner.load_cached_snapshot()
        if cached is not None and not cached.empty:
            self._adopt_snapshot(cached, announce=False)
            age_min = (time.time() - saved_at) / 60
            self._set_status(f"Loaded cached scan ({len(cached):,} stocks, "
                             f"{age_min:.0f}m old). Rescan to refresh.")
            self._load_persisted_intel_scores()
        else:
            self._set_status("No scan yet — press Scan Universe to build the table.")

    # ---- UI construction -----------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(8)

        # --- toolbar ---
        bar = QHBoxLayout()
        bar.setSpacing(8)

        bar.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(170)
        self._reload_preset_combo()
        self.preset_combo.currentIndexChanged.connect(self._on_preset_picked)
        bar.addWidget(self.preset_combo)

        save_btn = QPushButton("Save…")
        save_btn.setToolTip("Save the current filters as a preset")
        save_btn.clicked.connect(self._save_preset)
        bar.addWidget(save_btn)

        self.delete_preset_btn = QPushButton("Delete")
        self.delete_preset_btn.setProperty("danger", True)
        self.delete_preset_btn.clicked.connect(self._delete_preset)
        bar.addWidget(self.delete_preset_btn)

        bar.addStretch()

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("⌕  Ticker, company, sector, industry…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedWidth(240)
        self.search_edit.textChanged.connect(lambda _t: self._debounce.start())
        bar.addWidget(self.search_edit)

        export_btn = QPushButton("Export")
        menu = QMenu(export_btn)
        menu.addAction("Export CSV…", self._export_csv)
        menu.addAction("Export Excel…", self._export_excel)
        menu.addSeparator()
        menu.addAction("Copy table", self._copy_table)
        menu.addAction("Copy selected rows", self._copy_selected)
        menu.addAction("Copy tickers only", self._copy_tickers)
        export_btn.setMenu(menu)
        bar.addWidget(export_btn)

        self.intel_btn = QPushButton("🧠 Intel")
        self.intel_btn.setToolTip(
            "Compute the multi-pillar intelligence score for every scanned "
            "stock from cached data (no downloads). Runs automatically after "
            "a scan; press to re-score on demand.")
        self.intel_btn.clicked.connect(self._start_intel_scoring)
        bar.addWidget(self.intel_btn)

        self.live_btn = QPushButton("🔴 Live")
        self.live_btn.setCheckable(True)
        self.live_btn.setObjectName("toggleBtn")
        self.live_btn.setToolTip(
            "Auto-refresh the passing rows every 30s (day-trading mode). "
            f"Re-scans up to {LIVE_MAX_SYMBOLS} of the currently-visible symbols, "
            "not the whole universe.")
        self.live_btn.toggled.connect(self._on_live_toggled)
        bar.addWidget(self.live_btn)

        self.scan_btn = QPushButton("Scan Universe")
        self.scan_btn.setProperty("primary", True)
        self.scan_btn.setToolTip("Download data and compute indicators for every "
                                 "NYSE/NASDAQ/AMEX stock. First run takes a few "
                                 "minutes; later runs only fetch what changed.")
        self.scan_btn.clicked.connect(self._start_scan)
        bar.addWidget(self.scan_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("danger", True)
        self.cancel_btn.clicked.connect(self._cancel_scan)
        self.cancel_btn.setVisible(False)
        bar.addWidget(self.cancel_btn)
        root.addLayout(bar)

        # --- progress + status ---
        prog_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(10)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        prog_row.addWidget(self.progress, stretch=1)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet(theme.hint_label_style())
        prog_row.addWidget(self.status_label)
        root.addLayout(prog_row)

        # --- main splitter ---
        split = QSplitter(Qt.Horizontal)

        split.addWidget(self._build_filter_panel())

        center = QWidget()
        center_col = QVBoxLayout(center)
        center_col.setContentsMargins(0, 0, 0, 0)
        center_col.setSpacing(6)
        self.stats_label = QLabel("")
        self.stats_label.setStyleSheet(theme.hint_label_style())
        self.stats_label.setWordWrap(True)
        center_col.addWidget(self.stats_label)

        # The intel "why" bar: one line of top score drivers for the selected
        # row; hover for the full contribution tree.
        self.intel_explain = QLabel("")
        self.intel_explain.setStyleSheet(theme.hint_label_style())
        self.intel_explain.setWordWrap(True)
        self.intel_explain.setVisible(False)
        center_col.addWidget(self.intel_explain)

        self.model = SnapshotModel(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSortingEnabled(False)     # we run our own multi-sort
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._row_menu)
        self.table.doubleClicked.connect(self._on_double_click)
        self.table.selectionModel().selectionChanged.connect(self._on_selection)

        header = self.table.horizontalHeader()
        header.setSectionsMovable(True)
        header.setSectionsClickable(True)
        header.setDefaultSectionSize(84)
        header.setStretchLastSection(True)
        header.sectionClicked.connect(self._on_header_clicked)
        header.setContextMenuPolicy(Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self._header_menu)
        for i, spec in enumerate(COLUMNS):
            if spec.width:
                self.table.setColumnWidth(i, spec.width)
        center_col.addWidget(self.table, stretch=1)
        split.addWidget(center)

        right = QWidget()
        right_col = QVBoxLayout(right)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(6)
        self.preview = PreviewChart()
        self.preview.timeframeChanged.connect(self._on_preview_timeframe)
        right_col.addWidget(self.preview, stretch=1)
        actions = QHBoxLayout()
        watch_btn = QPushButton("＋ Watch")
        watch_btn.setToolTip("Add the selected stocks to your watchlist")
        watch_btn.clicked.connect(self._watch_selected)
        actions.addWidget(watch_btn)
        chart_btn = QPushButton("Open in Charts")
        chart_btn.clicked.connect(lambda: self._navigate(self.openChartRequested))
        actions.addWidget(chart_btn)
        news_btn = QPushButton("News")
        news_btn.clicked.connect(lambda: self._navigate(self.openNewsRequested))
        actions.addWidget(news_btn)
        right_col.addLayout(actions)
        split.addWidget(right)

        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setSizes([280, 680, 340])
        root.addWidget(split, stretch=1)

        QShortcut(QKeySequence("Ctrl+F"), self, self.search_edit.setFocus)

    def _build_filter_panel(self) -> QWidget:
        panel = QWidget()
        col = QVBoxLayout(panel)
        col.setContentsMargins(0, 0, 6, 0)
        col.setSpacing(8)

        top = QHBoxLayout()
        self.active_label = QLabel("No filters")
        self.active_label.setStyleSheet(theme.hint_label_style())
        top.addWidget(self.active_label)
        top.addStretch()
        reset_btn = QPushButton("Reset")
        reset_btn.setProperty("subtle", True)
        reset_btn.clicked.connect(self._reset_filters)
        top.addWidget(reset_btn)
        col.addLayout(top)

        self.filter_search = QLineEdit()
        self.filter_search.setPlaceholderText("⌕  Find a filter…")
        self.filter_search.setClearButtonEnabled(True)
        self.filter_search.textChanged.connect(self._apply_filter_search)
        col.addWidget(self.filter_search)

        self.filter_rows: dict[str, FilterRow] = {}
        self._category_boxes: dict[str, CollapsibleBox] = {}
        self._category_rows: dict[str, list[FilterRow]] = {}
        inner = QWidget()
        inner_col = QVBoxLayout(inner)
        inner_col.setContentsMargins(0, 0, 8, 0)
        inner_col.setSpacing(10)
        for category in flt.CATEGORY_ORDER:
            box = CollapsibleBox(category)
            self._category_boxes[category] = box
            self._category_rows[category] = []
            for fdef in flt.filters_in_category(category):
                row = FilterRow(fdef)
                row.changed.connect(self._on_filter_changed)
                self.filter_rows[fdef.key] = row
                self._category_rows[category].append(row)
                box.add_row(row)
            inner_col.addWidget(box)
        inner_col.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        col.addWidget(scroll, stretch=1)

        panel.setMinimumWidth(240)
        panel.setMaximumWidth(400)
        # Static choice lists that don't depend on scan data
        self.filter_rows["signal"].set_choices(["BUY", "HOLD", "SELL"])
        self.filter_rows["ichimoku_cloud"].set_choices(["above", "inside", "below"])
        return panel

    def _apply_filter_search(self, text: str):
        """Show only filters whose name/category matches; matching sections
        unfold for the duration of the search."""
        query = text.strip().lower()
        for category, box in self._category_boxes.items():
            any_visible = False
            for row in self._category_rows[category]:
                match = (not query
                         or query in row.fdef.label.lower()
                         or query in row.fdef.key
                         or query in category.lower())
                row.setVisible(match)
                any_visible = any_visible or match
            box.setVisible(any_visible)
            box.set_search_open(bool(query) and any_visible)

    # ---- filters / view refresh ----------------------------------------------

    def active_filters(self) -> dict:
        """Selections that actually constrain the current view. Skips rows
        disabled because their column is missing from this snapshot — those
        can't filter anything now, so they shouldn't inflate the active count
        or the mask (apply_filters would no-op them anyway)."""
        active = {}
        for key, row in self.filter_rows.items():
            if not row.isEnabled():
                continue
            selection = row.selection()
            if selection:
                active[key] = selection
        return active

    def all_selections(self) -> dict:
        """Every row's selection, including rows disabled by missing columns.
        Used for persistence so a saved filter over a column the current
        provider can't fill (e.g. short float) survives instead of being
        silently dropped when the app quits."""
        out = {}
        for key, row in self.filter_rows.items():
            selection = row.selection()
            if selection:
                out[key] = selection
        return out

    def set_active_filters(self, spec: dict):
        for key, row in self.filter_rows.items():
            row.set_selection(spec.get(key))
        self._debounce.start()

    def _on_filter_changed(self):
        self._debounce.start()

    def _reset_filters(self):
        self.set_active_filters({})
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(0)
        self.preset_combo.blockSignals(False)

    def _refresh_view(self):
        if self._snapshot is None or self._snapshot.empty:
            self.model.set_frame(pd.DataFrame())
            self._update_stats(pd.DataFrame())
            return
        table = self._snapshot
        mask = flt.apply_filters(table, self.active_filters())

        query = self.search_edit.text().strip().lower()
        if query:
            hit = pd.Series(False, index=table.index)
            for column in SEARCH_COLUMNS:
                if column in table.columns:
                    hit |= table[column].astype(str).str.lower().str.contains(
                        query, regex=False)
            mask &= hit

        view = table[mask]
        sort_cols = [(k, asc) for k, asc in self._sort if k in view.columns]
        if sort_cols:
            view = view.sort_values(by=[k for k, _ in sort_cols],
                                    ascending=[asc for _, asc in sort_cols],
                                    na_position="last", kind="stable")
        self.model.set_frame(view.reset_index(drop=True))

        active = self.active_filters()
        self.active_label.setText(
            "No filters" if not active else
            f"{len(active)} filter{'s' if len(active) != 1 else ''} active")
        for category, box in self._category_boxes.items():
            box.set_active_count(sum(
                1 for row in self._category_rows[category] if row.fdef.key in active))
        self._update_stats(view)

    def _update_stats(self, view: pd.DataFrame):
        if self._snapshot is None or self._snapshot.empty:
            self.stats_label.setText("")
            return

        def avg(col, fmt="{:,.1f}", money=False):
            if col not in view.columns or view[col].dropna().empty:
                return "—"
            value = view[col].mean()
            return fmt_compact(value, "$") if money else fmt.format(value)

        def extreme(col, best=True):
            if col not in view.columns or view[col].dropna().empty:
                return None
            idx = view[col].idxmax() if best else view[col].idxmin()
            row = view.loc[idx]
            return row["symbol"], row[col]

        parts = [
            f"<b>{len(view):,}</b> of {len(self._snapshot):,} pass",
            f"avg cap {avg('market_cap', money=True)}",
            f"avg vol {fmt_compact(view['volume'].mean()) if not view.empty else '—'}",
            f"avg RSI {avg('rsi14')}",
            f"avg chg {avg('change_pct', '{:+.2f}%')}",
            f"avg ATR {avg('atr_pct', '{:.2f}%')}",
        ]
        gain = extreme("change_pct", best=True)
        lose = extreme("change_pct", best=False)
        vol = extreme("volume", best=True)
        wild = extreme("atr_pct", best=True)
        if gain and math.isfinite(gain[1]):
            parts.append(f"top <span style='color:{theme.GREEN}'>{gain[0]} {gain[1]:+.1f}%</span>")
        if lose and math.isfinite(lose[1]):
            parts.append(f"worst <span style='color:{theme.RED}'>{lose[0]} {lose[1]:+.1f}%</span>")
        if vol and math.isfinite(vol[1]):
            parts.append(f"most volume {vol[0]} {fmt_compact(vol[1])}")
        if wild and math.isfinite(wild[1]):
            parts.append(f"most volatile {wild[0]} {wild[1]:.1f}%")
        if "last_updated" in self._snapshot.columns:
            stamp = self._snapshot["last_updated"].max()
            if isinstance(stamp, (int, float)) and math.isfinite(stamp):
                parts.append("updated " + datetime.fromtimestamp(stamp).strftime("%H:%M"))
        self.stats_label.setText("  ·  ".join(parts))

    # ---- sorting ---------------------------------------------------------------

    def _on_header_clicked(self, section: int):
        key = COLUMNS[section].key
        shift = QGuiApplication.keyboardModifiers() & Qt.ShiftModifier
        existing = next((i for i, (k, _a) in enumerate(self._sort) if k == key), None)
        if shift and self._sort:
            if existing is not None:
                k, asc = self._sort[existing]
                self._sort[existing] = (k, not asc)
            else:
                self._sort.append((key, False))
                self._sort = self._sort[:MAX_SORT_KEYS]
        else:
            if existing == 0:
                self._sort[0] = (key, not self._sort[0][1])
            else:
                self._sort = [(key, False)]
        header = self.table.horizontalHeader()
        header.setSortIndicatorShown(True)
        header.setSortIndicator(section,
                                Qt.AscendingOrder if self._sort[0][1] else Qt.DescendingOrder)
        self._refresh_view()

    # ---- scanning ----------------------------------------------------------------

    def _start_scan(self):
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self._stop_enrich()
        self.scan_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self._set_status("Starting scan…")

        self._scan_worker = ScanWorker(self)
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.finished_ok.connect(self._on_scan_done)
        self._scan_worker.failed.connect(self._on_scan_failed)
        self._scan_worker.start()

    def _cancel_scan(self):
        if self._scan_worker is not None:
            self._scan_worker.cancel()
            self._set_status("Cancelling…")

    def _on_scan_progress(self, done: int, total: int, message: str):
        if total > 1:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        self._set_status(message)

    def _on_scan_done(self, table: pd.DataFrame):
        self._scan_finished_ui()
        if table is None or table.empty:
            self.progress.setVisible(False)
            self._set_status("Scan returned no data — check your connection.")
            return
        self._adopt_snapshot(table)
        # Bar scan is done but company-data enrichment is usually the longer
        # phase; keep the bar visible (indeterminate until the first progress
        # tick) so the wait doesn't look stalled.
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        self._set_status(f"Scan complete: {len(table):,} stocks. "
                         "Loading company data in the background…")
        self._start_enrich()
        self._start_intel_scoring()

    def _on_scan_failed(self, message: str):
        self._scan_finished_ui()
        self.progress.setVisible(False)
        self._set_status(message)

    def _scan_finished_ui(self):
        self.scan_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)

    # ---- live (day-trading) refresh ------------------------------------------

    def _on_live_toggled(self, on: bool):
        if on:
            self._live_timer.start()
            self._tick_live()   # immediate first refresh, don't wait a full interval
        else:
            self._live_timer.stop()
            if self._snapshot is not None and not self._snapshot.empty:
                self._set_status("Live off.")

    def _live_target_symbols(self) -> list[dict]:
        """Identity rows for the currently-passing set, capped and ordered by the
        active sort so the top of what the user is looking at refreshes first."""
        view = self.model.frame()
        if view.empty:
            return []
        view = view.head(LIVE_MAX_SYMBOLS)
        cols = [c for c in ("symbol", "name", "exchange") if c in view.columns]
        return view[cols].to_dict("records")

    def _tick_live(self):
        if not self.live_btn.isChecked():
            return
        if self._snapshot is None or self._snapshot.empty:
            return
        # Don't compete with a full scan or a still-running prior live refresh.
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        if self._live_worker is not None and self._live_worker.isRunning():
            return
        targets = self._live_target_symbols()
        if not targets:
            return
        self._live_worker = LiveRefreshWorker(targets, self)
        self._live_worker.finished_ok.connect(self._on_live_rows)
        self._live_worker.failed.connect(self._on_live_failed)
        self._live_worker.start()
        self._set_status(f"Live: refreshing {len(targets)} symbol"
                         f"{'s' if len(targets) != 1 else ''}…")

    def _on_live_rows(self, mini: pd.DataFrame):
        if mini is None or mini.empty or self._snapshot is None:
            return
        self._merge_live_rows(mini)
        self._refresh_view_preserving()
        stamp = datetime.now().strftime("%H:%M:%S")
        self._set_status(f"Live: updated {len(mini)} rows at {stamp}.")

    def _on_live_failed(self, message: str):
        if message != "cancelled":
            self._set_status(f"Live refresh hiccup: {message}")

    def _merge_live_rows(self, mini: pd.DataFrame):
        """Overwrite the computed metric columns of matching rows in the full
        snapshot with fresh values, keyed by symbol. Identity, profile, and
        news columns are left untouched (the mini scan doesn't own them)."""
        snap = self._snapshot
        protected = {"name", "exchange", "news_count", *PROFILE_FIELDS}
        cols = [c for c in mini.columns
                if c in snap.columns and c != "symbol" and c not in protected]
        if not cols:
            return
        snap_i = snap.set_index("symbol")
        mini_i = mini.set_index("symbol")
        common = snap_i.index.intersection(mini_i.index)
        if len(common):
            snap_i.loc[common, cols] = mini_i.loc[common, cols]
        self._snapshot = snap_i.reset_index()

    # ---- intel scoring ---------------------------------------------------------

    def _start_intel_scoring(self):
        if self._snapshot is None or self._snapshot.empty:
            self._set_status("Nothing to score — run Scan Universe first.")
            return
        if self._intel_worker is not None and self._intel_worker.isRunning():
            return
        symbols = self._snapshot["symbol"].tolist()
        sectors = {}
        if "sector" in self._snapshot.columns:
            sectors = {row.symbol: row.sector
                       for row in self._snapshot[["symbol", "sector"]].itertuples()
                       if isinstance(row.sector, str) and row.sector}
        self.intel_btn.setEnabled(False)
        self._set_status(f"Intel: scoring {len(symbols):,} stocks from cache…")
        self._intel_worker = IntelScoreWorker(symbols, sectors, self)
        self._intel_worker.finished_ok.connect(self._on_intel_done)
        self._intel_worker.failed.connect(self._on_intel_failed)
        self._intel_worker.finished.connect(lambda: self.intel_btn.setEnabled(True))
        self._intel_worker.start()

    def _on_intel_done(self, scores: dict, cards: dict, summary: str):
        self._intel_cards = cards
        self._merge_intel_scores(scores)
        self._refresh_view_preserving()
        self._set_status(f"Intel: {summary}")

    def _on_intel_failed(self, message: str):
        self._set_status(f"Intel scoring failed: {message}")

    def _merge_intel_scores(self, scores: dict):
        if self._snapshot is None:
            return
        self._snapshot["intel_score"] = [
            scores.get(sym, float("nan")) for sym in self._snapshot["symbol"]]

    def _load_persisted_intel_scores(self):
        """Cheap startup path: merge the most recent persisted sweep's scores
        (full cards need a fresh sweep; pillar points still power the bar)."""
        try:
            from datetime import date

            from app.intel.data.pit import PointInTimeStore
            from app.storage import APP_SUPPORT_DIR

            pit = PointInTimeStore(APP_SUPPORT_DIR / "intel")
            frame = pit.as_of("scores", date.today(), key="composite")
            if frame is None or "intel_score" not in frame.columns:
                return
            self._merge_intel_scores(frame["intel_score"].to_dict())
            self._intel_pillar_points = frame  # pts_* columns for the bar
            self._refresh_view()
        except Exception:  # noqa: BLE001 — scores are a bonus, never a blocker
            log.exception("Couldn't load persisted intel scores")

    def _update_intel_explain(self, symbol: str | None):
        if not symbol:
            self.intel_explain.setVisible(False)
            return
        card = self._intel_cards.get(symbol)
        if card is not None:
            self.intel_explain.setText(
                f"🧠 {symbol} intel {card.total:.0f} — {card.top_drivers()}")
            self.intel_explain.setToolTip(f"<pre>{card.explain()}</pre>")
            self.intel_explain.setVisible(True)
            return
        pillars = getattr(self, "_intel_pillar_points", None)
        if pillars is not None and symbol in pillars.index:
            row = pillars.loc[symbol]
            parts = [f"{col[4:]} {row[col]:+.1f}" for col in pillars.columns
                     if col.startswith("pts_") and math.isfinite(row[col])]
            score = row.get("intel_score", float("nan"))
            if math.isfinite(score):
                self.intel_explain.setText(
                    f"🧠 {symbol} intel {score:.0f} (persisted) — "
                    + " · ".join(parts)
                    + "  ·  press 🧠 Intel for the full breakdown")
                self.intel_explain.setToolTip("")
                self.intel_explain.setVisible(True)
                return
        self.intel_explain.setVisible(False)

    def _refresh_view_preserving(self):
        """Re-run the filter/sort/view but keep the user's scroll position and
        row selection — set_frame() resets the model, which otherwise jumps the
        table to the top and drops the selection on every live tick."""
        vbar = self.table.verticalScrollBar()
        scroll = vbar.value()
        selected = set(self._selected_symbols())
        self._refresh_view()
        if selected:
            sel_model = self.table.selectionModel()
            last_col = self.model.columnCount() - 1
            selection = QItemSelection()
            for r in range(self.model.rowCount()):
                if self.model.symbol_at(r) in selected:
                    selection.select(self.model.index(r, 0),
                                     self.model.index(r, last_col))
            sel_model.blockSignals(True)
            sel_model.select(selection,
                             QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
            sel_model.blockSignals(False)
        vbar.setValue(min(scroll, vbar.maximum()))

    def _adopt_snapshot(self, table: pd.DataFrame, announce: bool = True):
        table = table.copy()
        self._attach_news_counts(table)
        self._snapshot = table
        self._refresh_availability()
        self._refresh_choice_filters()
        self._refresh_view()

    def _attach_news_counts(self, table: pd.DataFrame):
        """News-engine signals per symbol over the last 7 days, from the local
        news/discovery histories (no network; N/A never fabricated)."""
        try:
            state = load_state()
            cutoff = datetime.now(timezone.utc) - timedelta(days=7)
            counts: dict[str, int] = {}
            for entry in state.get("news_history", []) + state.get("discovery_history", []):
                try:
                    when = datetime.fromisoformat(entry.get("timestamp", ""))
                except ValueError:
                    continue
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                else:
                    when = when.astimezone(timezone.utc)
                if when >= cutoff:
                    symbol = entry.get("symbol", "")
                    counts[symbol] = counts.get(symbol, 0) + 1
            table["news_count"] = [float(counts.get(s, 0)) for s in table["symbol"]]
        except Exception:
            log.exception("Couldn't attach news counts")
            table["news_count"] = 0.0

    def _refresh_availability(self):
        available = flt.available_columns(self._snapshot)
        for key, row in self.filter_rows.items():
            row.set_available(row.fdef.column in available)

    def _refresh_choice_filters(self):
        for key in ("sector", "industry", "country", "exchange", "recommendation"):
            row = self.filter_rows.get(key)
            if row is not None:
                row.set_choices(flt.choice_values(self._snapshot, key))

    # ---- enrichment ----------------------------------------------------------------

    def _start_enrich(self):
        if self._snapshot is None or self._snapshot.empty:
            return
        if self._enrich_worker is not None and self._enrich_worker.isRunning():
            return
        # Filtered rows first so what the user is looking at fills in first.
        visible = self.model.frame()
        ordered = list(dict.fromkeys(
            (visible["symbol"].tolist() if not visible.empty else [])
            + self._snapshot["symbol"].tolist()))
        self._enrich_worker = EnrichWorker(ordered, self)
        self._enrich_worker.progress.connect(self._on_enrich_progress)
        self._enrich_worker.profiles_ready.connect(self._on_profiles_ready)
        self._enrich_worker.start()

    def _stop_enrich(self):
        if self._enrich_worker is not None and self._enrich_worker.isRunning():
            self._enrich_worker.cancel()
            self._enrich_worker.wait(10_000)
        self._enrich_worker = None

    def _on_enrich_progress(self, done: int, total: int, message: str):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
            self.progress.setVisible(True)
        self._set_status(message)
        # Fold finished profiles into the table periodically, not per-symbol.
        if time.time() - self._last_enrich_refresh > 20:
            self._last_enrich_refresh = time.time()
            self._on_profiles_ready(None)

    def _on_profiles_ready(self, profiles):
        if self._snapshot is None:
            return
        from app.screener import store
        profiles = profiles if profiles is not None else store.load_profiles()
        self._snapshot = scanner.merge_profiles(self._snapshot, profiles)
        store.save_snapshot(self._snapshot)
        self._refresh_availability()
        self._refresh_choice_filters()
        self._refresh_view()
        if profiles and self._enrich_worker is not None and not self._enrich_worker.isRunning():
            self.progress.setVisible(False)
            self._set_status("Company data loaded.")

    # ---- selection / preview --------------------------------------------------------

    def _selected_symbols(self) -> list[str]:
        rows = {index.row() for index in self.table.selectionModel().selectedRows()}
        symbols = [self.model.symbol_at(r) for r in sorted(rows)]
        return [s for s in symbols if s]

    def _on_selection(self, _selected, _deselected):
        symbols = self._selected_symbols()
        self._update_intel_explain(symbols[0] if symbols else None)
        if symbols:
            self._request_preview(symbols[0], self.preview.timeframe)

    def _on_preview_timeframe(self, timeframe: str):
        symbols = self._selected_symbols()
        if symbols:
            self._request_preview(symbols[0], timeframe)

    def _request_preview(self, symbol: str, timeframe: str):
        self._preview_generation += 1
        generation = self._preview_generation
        self.preview.set_loading(symbol)
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._pending_preview = (symbol, timeframe)
            return
        self._launch_preview(generation, symbol, timeframe)

    def _launch_preview(self, generation: int, symbol: str, timeframe: str):
        self._preview_worker = PreviewWorker(generation, symbol, timeframe, self)
        self._preview_worker.ready.connect(self._on_preview_ready)
        self._preview_worker.failed.connect(self._on_preview_failed)
        self._preview_worker.finished.connect(self._on_preview_finished)
        self._preview_worker.start()

    def _on_preview_finished(self):
        if self._pending_preview is not None:
            symbol, timeframe = self._pending_preview
            self._pending_preview = None
            self._preview_generation += 1
            self._launch_preview(self._preview_generation, symbol, timeframe)

    def _on_preview_ready(self, generation: int, payload):
        if generation == self._preview_generation:
            self.preview.set_data(payload or {})

    def _on_preview_failed(self, generation: int, symbol: str, message: str):
        if generation == self._preview_generation:
            self.preview.set_error(symbol, message)

    # ---- row actions -------------------------------------------------------------------

    def _on_double_click(self, index):
        symbol = self.model.symbol_at(index.row())
        if symbol:
            self.openChartRequested.emit(symbol)

    def _navigate(self, signal: Signal):
        symbols = self._selected_symbols()
        if symbols:
            signal.emit(symbols[0])

    def _watch_selected(self):
        if self.portfolio_tab is None:
            return
        added = 0
        frame = self.model.frame()
        for symbol in self._selected_symbols():
            row = frame[frame["symbol"] == symbol]
            price = float(row["price"].iloc[0]) if not row.empty and math.isfinite(
                row["price"].iloc[0]) else None
            change = float(row["change_pct"].iloc[0]) if not row.empty and math.isfinite(
                row["change_pct"].iloc[0]) else None
            if self.portfolio_tab.add_watch_symbol(symbol, price=price, intraday_pct=change):
                added += 1
        if added:
            self._set_status(f"Added {added} symbol{'s' if added != 1 else ''} to watchlist.")

    def _row_menu(self, pos: QPoint):
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        if not self.table.selectionModel().isRowSelected(index.row()):
            self.table.selectRow(index.row())
        symbol = self.model.symbol_at(index.row())
        menu = QMenu(self)
        menu.addAction(f"＋ Add to watchlist", self._watch_selected)
        menu.addAction(f"Open {symbol} in Charts",
                       lambda: self.openChartRequested.emit(symbol))
        menu.addAction(f"Scan news for {symbol}",
                       lambda: self.openNewsRequested.emit(symbol))
        menu.addSeparator()
        menu.addAction("Copy selected rows", self._copy_selected)
        menu.addAction("Copy tickers only", self._copy_tickers)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _header_menu(self, pos: QPoint):
        menu = QMenu(self)
        for i, spec in enumerate(COLUMNS):
            action = QAction(spec.header, menu)
            action.setCheckable(True)
            action.setChecked(not self.table.isColumnHidden(i))
            action.toggled.connect(
                lambda checked, col=i: self.table.setColumnHidden(col, not checked))
            menu.addAction(action)
        menu.exec(self.table.horizontalHeader().mapToGlobal(pos))

    # ---- presets ----------------------------------------------------------------------

    def _reload_preset_combo(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("— choose —")
        for name in presets.all_presets():
            self.preset_combo.addItem(name)
        self.preset_combo.blockSignals(False)

    def _on_preset_picked(self, index: int):
        if index <= 0:
            return
        name = self.preset_combo.currentText()
        spec = presets.all_presets().get(name)
        if spec is not None:
            self.set_active_filters(spec)
            self.delete_preset_btn.setEnabled(not presets.is_builtin(name))

    def _save_preset(self):
        active = self.active_filters()
        if not active:
            self._set_status("Nothing to save — no filters are active.")
            return
        name, ok = QInputDialog.getText(self, "Save preset", "Preset name:")
        name = (name or "").strip()
        if not ok or not name:
            return
        presets.save_preset(name, active)
        self._reload_preset_combo()
        self.preset_combo.setCurrentText(name)
        self._set_status(f"Preset “{name}” saved.")

    def _delete_preset(self):
        name = self.preset_combo.currentText()
        if self.preset_combo.currentIndex() <= 0:
            return
        if presets.is_builtin(name):
            self._set_status("Built-in presets can't be deleted.")
            return
        if QMessageBox.question(self, "Delete preset",
                                f"Delete preset “{name}”?") != QMessageBox.Yes:
            return
        presets.delete_preset(name)
        self._reload_preset_combo()
        self._set_status(f"Preset “{name}” deleted.")

    # ---- export -------------------------------------------------------------------------

    def _export_frame(self) -> pd.DataFrame:
        frame = self.model.frame()
        keys = [c.key for i, c in enumerate(COLUMNS) if not self.table.isColumnHidden(i)]
        return frame[[k for k in keys if k in frame.columns]]

    def _export_csv(self):
        frame = self._export_frame()
        if frame.empty:
            self._set_status("Nothing to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "screener.csv",
                                              "CSV files (*.csv)")
        if path:
            frame.to_csv(path, index=False)
            self._set_status(f"Exported {len(frame):,} rows to {path}")

    def _export_excel(self):
        frame = self._export_frame()
        if frame.empty:
            self._set_status("Nothing to export.")
            return
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            self._set_status("Excel export needs the openpyxl package "
                             "(pip install openpyxl) — use CSV instead.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Excel", "screener.xlsx",
                                              "Excel files (*.xlsx)")
        if path:
            frame.to_excel(path, index=False)
            self._set_status(f"Exported {len(frame):,} rows to {path}")

    def _copy_table(self):
        frame = self._export_frame()
        QGuiApplication.clipboard().setText(frame.to_csv(sep="\t", index=False))
        self._set_status(f"Copied {len(frame):,} rows to clipboard.")

    def _copy_selected(self):
        symbols = set(self._selected_symbols())
        frame = self._export_frame()
        frame = frame[frame["symbol"].isin(symbols)]
        QGuiApplication.clipboard().setText(frame.to_csv(sep="\t", index=False))
        self._set_status(f"Copied {len(frame):,} selected rows.")

    def _copy_tickers(self):
        symbols = self._selected_symbols() or self.model.frame()["symbol"].tolist()
        QGuiApplication.clipboard().setText(", ".join(symbols))
        self._set_status(f"Copied {len(symbols):,} tickers.")

    # ---- persistence / lifecycle ---------------------------------------------------------

    def _load_persisted(self):
        state = load_state()
        saved_filters = state.get("screener_last_filters") or {}
        if saved_filters:
            self.set_active_filters(saved_filters)
        hidden = set(state.get("screener_hidden_columns") or [])
        for i, spec in enumerate(COLUMNS):
            if spec.key in hidden:
                self.table.setColumnHidden(i, True)
        for category in state.get("screener_collapsed_categories") or []:
            box = self._category_boxes.get(category)
            if box is not None:
                box.set_collapsed(True)
        if state.get("screener_live"):
            # Reflect the persisted state without kicking off polling now —
            # showEvent starts the timer once the tab is actually visible.
            self.live_btn.blockSignals(True)
            self.live_btn.setChecked(True)
            self.live_btn.blockSignals(False)

    def _set_status(self, text: str):
        self.status_label.setText(text)

    # ---- tab visibility ------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        # Resume live polling when the tab comes back into view.
        if self.live_btn.isChecked() and not self._live_timer.isActive():
            self._live_timer.start()
            self._tick_live()

    def hideEvent(self, event):
        super().hideEvent(event)
        # Don't poll a tab the user isn't looking at.
        self._live_timer.stop()

    def _stop_live(self):
        self._live_timer.stop()
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.cancel()
            self._live_worker.wait(10_000)
        self._live_worker = None

    def shutdown(self):
        try:
            state = load_state()
            state["screener_last_filters"] = self.all_selections()
            state["screener_hidden_columns"] = [
                spec.key for i, spec in enumerate(COLUMNS)
                if self.table.isColumnHidden(i)]
            state["screener_collapsed_categories"] = [
                category for category, box in self._category_boxes.items()
                if box.is_collapsed()]
            state["screener_live"] = self.live_btn.isChecked()
            save_state(state)
        except Exception:
            log.exception("Couldn't persist screener state")
        self._stop_live()
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.cancel()
            self._scan_worker.wait(10_000)
        self._stop_enrich()
        if self._intel_worker is not None and self._intel_worker.isRunning():
            self._intel_worker.cancel()
            self._intel_worker.wait(30_000)
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._preview_worker.wait(5_000)
