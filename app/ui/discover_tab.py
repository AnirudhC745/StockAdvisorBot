"""Discover tab: market-wide buy ideas from the news, beyond your watchlist.

A background thread periodically runs app.discovery over Finnhub's market
news, and every NEW strong BUY discovery raises a macOS notification carrying
the reason to buy, importance rating, and confidence score. The table shows
the full picture: live price, day move, analyst upside, event type, and the
engine's reasoning. One click adds a discovery to the Portfolio watchlist so
the regular signal engines start tracking it.
"""

import datetime
import threading

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app import discovery
from app.notifier import send_macos_notification
from app.storage import load_state, save_state
from app.ui import theme

_SCAN_INTERVAL_SECONDS = 900  # market-wide feed refreshes slowly; 15 min
_MAX_SEEN = 500
_MAX_HISTORY = 200
_COLUMNS = ["Stock", "Price", "Day %", "Analyst upside", "Imp", "Conf",
            "Event", "Reason to buy", "Source", "When"]


class DiscoveryThread(QThread):
    results_ready = Signal(list)     # ranked discovery records (this scan)
    status_message = Signal(str)
    discovered = Signal(dict)        # a NEW strong buy (already de-duped)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

    def scan_now(self):
        self._wake_event.set()

    def stop(self):
        self._stop_event.set()
        self._wake_event.set()

    def run(self):
        first = True
        while not self._stop_event.is_set():
            try:
                self._scan_once()
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                self.status_message.emit(f"Discovery error: {exc}")
            self._wake_event.wait(timeout=10 if first else _SCAN_INTERVAL_SECONDS)
            self._wake_event.clear()
            first = False

    def _scan_once(self):
        state = load_state()
        settings = state["settings"]
        if not settings.get("discovery_enabled", True):
            self.status_message.emit("Discovery is turned off (Settings).")
            return
        if not state.get("finnhub_api_key", ""):
            self.status_message.emit("Add a Finnhub API key in Settings to discover stocks.")
            return

        self.status_message.emit("Scanning market news for buy ideas…")
        records = discovery.discover_buys(state, status=self.status_message.emit)

        seen = set(state.get("seen_discovery_keys", []))
        # First run ever: baseline silently so launch day doesn't fire a
        # notification burst for stories that are hours old.
        is_baseline = not seen and not state.get("discovery_history")
        fresh = []
        for rec in records:
            key = discovery.dedupe_key(rec)
            if key in seen:
                continue
            seen.add(key)
            if not is_baseline:
                fresh.append(rec)

        if fresh or is_baseline:
            state["discovery_history"] = (
                fresh + state.get("discovery_history", [])
            )[:_MAX_HISTORY]
            state["seen_discovery_keys"] = list(seen)[-_MAX_SEEN:]
            save_state(state)

        for rec in fresh:
            self.discovered.emit(rec)
            upside = rec.get("analyst_upside_pct")
            extra = f" · analysts see +{upside:.0f}%" if upside and upside > 0 else ""
            send_macos_notification(
                title=f"◎ Buy idea: {rec['symbol']}",
                subtitle=(f"{rec['event_type']} · importance {rec['importance']} · "
                          f"confidence {rec['confidence']}{extra}"),
                message=rec["headline"][:180],
            )

        self.results_ready.emit(records)
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        self.status_message.emit(
            f"Last discovery scan {stamp} · {len(records)} candidate(s) · "
            f"{len(fresh)} new"
        )


class DiscoverTab(QWidget):
    def __init__(self, portfolio_tab, parent=None):
        super().__init__(parent)
        self.portfolio_tab = portfolio_tab
        self._records = []
        self._build_ui()
        self._load_history()

        self._thread = DiscoveryThread()
        self._thread.results_ready.connect(self._on_results)
        self._thread.status_message.connect(self.status_label.setText)
        self._thread.start()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("◎ Discover")
        title.setStyleSheet(theme.title_label_style())
        header.addWidget(title)
        hint = QLabel("Buy ideas found in market-wide news — stocks you don't "
                      "own or watch yet. You'll get a notification for each new one.")
        hint.setStyleSheet(theme.hint_label_style())
        hint.setWordWrap(True)
        header.addWidget(hint, stretch=1)
        self.watch_btn = QPushButton("＋ Watch selected")
        self.watch_btn.clicked.connect(self._watch_selected)
        header.addWidget(self.watch_btn)
        scan_btn = QPushButton("Scan Now")
        scan_btn.setProperty("primary", True)
        scan_btn.clicked.connect(self._scan_now)
        header.addWidget(scan_btn)
        root.addLayout(header)

        self.status_label = QLabel("Starting discovery scan…")
        self.status_label.setStyleSheet(theme.hint_label_style())
        root.addWidget(self.status_label)

        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(_COLUMNS)
        hh = self.table.horizontalHeader()
        for col in range(len(_COLUMNS)):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(7, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.cellDoubleClicked.connect(self._open_article)
        root.addWidget(self.table, stretch=1)

        self.empty_state = QLabel(
            "◎  No buy ideas yet.\n\n"
            "The bot scans market-wide headlines every 15 minutes for strong,\n"
            "news-backed BUY signals on stocks outside your watchlist.\n"
            "Press \"Scan Now\" to check immediately."
        )
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setStyleSheet(theme.hint_label_style() + " font-size: 14px; line-height: 22px;")
        root.addWidget(self.empty_state, stretch=1)
        self._update_empty_state()

    # --- data ------------------------------------------------------------------
    def _load_history(self):
        history = load_state().get("discovery_history", [])
        if history:
            self._records = history
            self._refresh_table()

    def _on_results(self, records):
        if records:
            self._records = records
            self._refresh_table()

    def _scan_now(self):
        self.status_label.setText("Scanning…")
        self._thread.scan_now()

    # --- table -----------------------------------------------------------------
    def _refresh_table(self):
        self.table.setRowCount(0)
        for rec in self._records:
            self._insert_row(rec)
        self._update_empty_state()

    def _insert_row(self, rec):
        row = self.table.rowCount()
        self.table.insertRow(row)
        price = rec.get("price")
        change = rec.get("change_pct")
        upside = rec.get("analyst_upside_pct")
        reco = rec.get("recommendation", "")
        when = str(rec.get("published", ""))[:16].replace("T", "  ")
        reason = f"{rec.get('event_type', '')}: {rec.get('headline', '')}"
        values = [
            rec["symbol"],
            f"${price:,.2f}" if price else "—",
            f"{change:+.1f}%" if change is not None else "—",
            (f"+{upside:.0f}%" + (f" ({reco})" if reco else "")) if upside is not None else "—",
            str(rec.get("importance", "")),
            str(rec.get("confidence", "")),
            rec.get("event_type", ""),
            reason,
            rec.get("source", "") or "—",
            when,
        ]
        tooltip = (f"{rec.get('company', rec['symbol'])}\n\n"
                   f"{rec.get('reasoning', '')}\n\nDouble-click to open the article.")
        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setToolTip(tooltip)
            if col == 0:
                f = QFont()
                f.setBold(True)
                item.setFont(f)
                item.setForeground(QColor(theme.BUY))
                item.setData(Qt.UserRole, rec)
            if col == 2 and change is not None:
                item.setForeground(QColor(theme.BUY if change >= 0 else theme.SELL))
            self.table.setItem(row, col, item)

    def _selected_record(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return item.data(Qt.UserRole) if item else None

    def _watch_selected(self):
        rec = self._selected_record()
        if rec is None:
            self.status_label.setText("Select a discovery first.")
            return
        added = self.portfolio_tab.add_watch_symbol(
            rec["symbol"], rec.get("price"), rec.get("change_pct")
        )
        self.status_label.setText(
            f"{rec['symbol']} added to your watchlist — the bot now tracks it."
            if added else f"{rec['symbol']} is already on your watchlist."
        )

    def _open_article(self, row, _col):
        item = self.table.item(row, 0)
        rec = item.data(Qt.UserRole) if item else None
        if rec and rec.get("url"):
            QDesktopServices.openUrl(QUrl(rec["url"]))

    def _update_empty_state(self):
        has_rows = self.table.rowCount() > 0
        self.table.setVisible(has_rows)
        self.empty_state.setVisible(not has_rows)

    # --- lifecycle ---------------------------------------------------------------
    def shutdown(self):
        self._thread.stop()
        self._thread.wait(5000)
