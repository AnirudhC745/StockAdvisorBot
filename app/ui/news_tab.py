"""News-signal tab: scans watchlist/holdings headlines, scores them BUY/SELL/
HOLD via the news engine, shows them in a sortable table, and raises a
notification (once) for each new strong signal.

The scan runs on a dedicated background thread so a slow LLM read never blocks
the UI, mirroring the ChartsTab refresh-thread pattern. Strong new signals are
written to state['news_history'] and de-duped via state['seen_news_keys'] so
the same story doesn't re-alert every cycle.
"""

import datetime
import threading

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app import news_analyzer, news_relevance
from app.news_data import fetch_company_name, fetch_company_news
from app.notifier import send_macos_notification
from app.storage import load_state, save_state, watchlist_symbols
from app.ui import theme

_SCAN_INTERVAL_SECONDS = 600  # 10 minutes; news moves slower than price
_MAX_SEEN_KEYS = 1000
_COLUMNS = ["Signal", "Symbol", "Event", "Imp", "Conf", "Headline", "Source", "When"]


class NewsScanThread(QThread):
    results_ready = Signal(list, str)   # (list[NewsSignal], backend_label)
    status_message = Signal(str)
    signal_alerted = Signal(dict)       # a new strong signal, for the Signals tab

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
        # Initial wait is short so the first scan happens right after launch.
        first = True
        while not self._stop_event.is_set():
            try:
                self._scan_once()
            except Exception as exc:  # noqa: BLE001 - keep the scan loop alive
                self.status_message.emit(f"News scan error: {exc}")
            self._wake_event.wait(timeout=5 if first else _SCAN_INTERVAL_SECONDS)
            self._wake_event.clear()
            first = False

    def _scan_once(self):
        state = load_state()
        settings = state["settings"]
        if not settings.get("news_enabled", True):
            self.status_message.emit("News scanning is turned off (Settings).")
            return

        key = state.get("finnhub_api_key", "")
        if not key:
            self.status_message.emit("Add a Finnhub API key in Settings to scan news.")
            return

        symbols = sorted({h["symbol"] for h in state["holdings"]} | set(watchlist_symbols(state)))
        if not symbols:
            self.status_message.emit("No stocks to scan — add some in Portfolio.")
            return

        lookback = settings.get("news_lookback_days", 7)
        seen = set(state.get("seen_news_keys", []))
        # First run ever: establish a baseline silently. Every current strong
        # signal would otherwise look "new" and fire a burst of notifications.
        is_baseline = not seen and not state.get("news_history")
        all_signals = []
        backend_label = "rule_based"
        new_alerts = []

        # Relevance filtering: Finnhub's company-news feed is generous, so
        # each article must prove it's actually about the symbol before it
        # gets scored. Name matching needs the official company name, cached
        # per symbol (one profile lookup per new symbol, ever).
        relevance_on = settings.get("news_relevance_enabled", True)
        company_names = state.get("company_names", {})
        names_updated = False
        filtered_out = 0

        self.status_message.emit(f"Scanning news for {len(symbols)} stock(s)…")
        for symbol in symbols:
            if self._stop_event.is_set():
                return
            articles = fetch_company_news(symbol, key, lookback)
            if not articles:
                continue
            if relevance_on:
                if symbol not in company_names:
                    company_names[symbol] = fetch_company_name(symbol, key)
                    names_updated = True
                before = len(articles)
                articles = news_relevance.filter_articles(
                    articles, symbol, company_names[symbol], settings=settings
                )
                filtered_out += before - len(articles)
                if not articles:
                    continue
            signals, backend_label = news_analyzer.analyze(articles, settings)
            all_signals.extend(signals)

            for sig in signals:
                if sig.signal in ("BUY", "SELL"):
                    dkey = sig.dedupe_key()
                    if dkey not in seen:
                        seen.add(dkey)
                        if not is_baseline:
                            new_alerts.append(sig.to_record())

        # Persist seen keys (so a baseline scan won't re-alert next cycle),
        # any genuinely new strong signals, and freshly resolved company names.
        if new_alerts or is_baseline or names_updated:
            if new_alerts:
                state["news_history"] = (new_alerts + state.get("news_history", []))[:500]
            state["seen_news_keys"] = list(seen)[-_MAX_SEEN_KEYS:]
            state["company_names"] = company_names
            save_state(state)
            for record in new_alerts:
                self.signal_alerted.emit(record)
                send_macos_notification(
                    title=f"{record['signal']}: {record['symbol']} (news)",
                    subtitle=f"{record['event_type']} · importance {record['importance']}",
                    message=record["headline"][:180],
                )

        all_signals.sort(key=lambda s: s.importance, reverse=True)
        self.results_ready.emit(all_signals, backend_label)
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        filtered_note = f" · {filtered_out} off-topic filtered" if filtered_out else ""
        self.status_message.emit(
            f"Last news scan {stamp} · {backend_label} · "
            f"{len(new_alerts)} new signal(s){filtered_note}"
        )


class NewsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._signals = []
        self._build_ui()

        self._scan_thread = NewsScanThread()
        self._scan_thread.results_ready.connect(self._on_results)
        self._scan_thread.status_message.connect(self._on_status)
        self._scan_thread.start()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("◉ News signals")
        title.setStyleSheet(theme.title_label_style())
        header.addWidget(title)
        header.addWidget(
            _hint("Recent headlines for your stocks, scored BUY / SELL / HOLD.")
        )
        header.addStretch()

        self._filter = QComboBox()
        self._filter.addItem("Signals only (BUY/SELL)", "signals")
        self._filter.addItem("Everything (incl. HOLD)", "all")
        self._filter.currentIndexChanged.connect(self._refresh_table)
        header.addWidget(self._filter)

        self._scan_btn = QPushButton("Scan Now")
        self._scan_btn.setProperty("primary", True)
        self._scan_btn.clicked.connect(self._on_scan_now)
        header.addWidget(self._scan_btn)
        root.addLayout(header)

        self.status_label = QLabel("Starting news scan…")
        self.status_label.setStyleSheet(theme.hint_label_style())
        root.addWidget(self.status_label)

        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(_COLUMNS)
        hh = self.table.horizontalHeader()
        for col in range(len(_COLUMNS)):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.Stretch)  # headline column
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.cellDoubleClicked.connect(self._open_article)
        root.addWidget(self.table, stretch=1)

        self.empty_state = QLabel(
            "◉  No news signals yet.\n\n"
            "1. Add a Finnhub API key in Settings (free at finnhub.io)\n"
            "2. Add stocks in Portfolio\n"
            "3. Press \"Scan Now\" — headlines get scored into BUY / SELL / HOLD"
        )
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setStyleSheet(theme.hint_label_style() + " font-size: 14px; line-height: 22px;")
        root.addWidget(self.empty_state, stretch=1)
        self._update_empty_state()

    # --- thread callbacks -----------------------------------------------------

    def _on_results(self, signals, backend_label):
        self._signals = signals
        self._refresh_table()

    def _on_status(self, message):
        self.status_label.setText(message)

    def _on_scan_now(self):
        self.status_label.setText("Scanning…")
        self._scan_thread.scan_now()

    # --- table ----------------------------------------------------------------

    def _visible_signals(self):
        if self._filter.currentData() == "signals":
            return [s for s in self._signals if s.signal in ("BUY", "SELL")]
        return list(self._signals)

    def _refresh_table(self):
        rows = self._visible_signals()
        self.table.setRowCount(0)
        for sig in rows:
            self._insert_row(sig)
        self._update_empty_state(has_rows=bool(rows))

    def _insert_row(self, sig):
        row = self.table.rowCount()
        self.table.insertRow(row)

        when = sig.published.astimezone().strftime("%m-%d %H:%M")
        values = [
            sig.signal,
            sig.symbol,
            sig.event_type,
            str(sig.importance),
            str(sig.confidence),
            sig.headline,
            sig.source or "—",
            when,
        ]
        color = None
        if sig.signal == "BUY":
            color = QColor(theme.BUY)
        elif sig.signal == "SELL":
            color = QColor(theme.SELL)

        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setToolTip(sig.reasoning)
            if col in (0, 1) and color is not None:  # signal + symbol stand out
                f = QFont()
                f.setBold(True)
                item.setFont(f)
                item.setForeground(color)
            self.table.setItem(row, col, item)
        # Stash the URL on the row's first item for double-click handling.
        self.table.item(row, 0).setData(Qt.UserRole, sig.url)

    def _open_article(self, row, _col):
        item = self.table.item(row, 0)
        if item is None:
            return
        url = item.data(Qt.UserRole)
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _update_empty_state(self, has_rows=False):
        self.empty_state.setVisible(not has_rows)
        self.table.setVisible(has_rows)

    # --- lifecycle ------------------------------------------------------------

    def shutdown(self):
        self._scan_thread.stop()
        self._scan_thread.wait(5000)


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(theme.hint_label_style())
    label.setWordWrap(True)
    return label
