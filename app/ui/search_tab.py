"""Search tab: find any stock by company name or ticker, preview it, watch it.

Search hits Yahoo Finance's autocomplete endpoint (via yfinance's Search),
so fuzzy company-name queries like "apple" or "nvidia" resolve to tickers
without the user needing to know the symbol. Selecting a result opens the
same full chart used by the Charts tab's detail view — timeframes from 1m to
5Y, line/candles, pan/zoom, crosshair, volume, key stats — plus a one-click
"Watch" button that drops the stock into the Portfolio watchlist (autosaved).

Search and data lookups run on one-shot background threads (same pattern as
WatchlistPriceThread) so typing never blocks on the network. Rapid keystrokes
are debounced, and every response is tagged with its request so a slow stale
reply can't clobber a newer one.
"""

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.chart_data import DEFAULT_TIMEFRAME, TIMEFRAMES
from app.ui import theme
from app.ui.detail_chart import DetailChartWidget

RESULT_COLUMNS = ["Symbol", "Company", "Exchange", "Type", "Sector"]
RES_COL_SYMBOL, RES_COL_COMPANY, RES_COL_EXCHANGE, RES_COL_TYPE, RES_COL_SECTOR = range(5)

# Only things the rest of the app can actually track (quotes, bars, strategies).
_SEARCHABLE_TYPES = ("EQUITY", "ETF")


class SearchThread(QThread):
    """One-shot symbol lookup against Yahoo's autocomplete."""

    results_ready = Signal(str, list)   # query, [quote dicts]
    search_failed = Signal(str, str)    # query, error message

    def __init__(self, query, parent=None):
        super().__init__(parent)
        self._query = query

    def run(self):
        import yfinance as yf

        try:
            found = yf.Search(
                self._query, max_results=12, news_count=0, enable_fuzzy_query=True
            )
            quotes = [
                q for q in found.quotes
                if q.get("symbol") and q.get("quoteType") in _SEARCHABLE_TYPES
            ]
            self.results_ready.emit(self._query, quotes)
        except Exception as exc:  # noqa: BLE001 - network errors go to the status line
            self.search_failed.emit(self._query, str(exc))


class DetailThread(QThread):
    """One-shot fetch of chart bars (at a given timeframe) for the selected
    result, plus key stats when the symbol just changed (stats don't vary by
    timeframe, so timeframe flips reuse the cached ones)."""

    detail_ready = Signal(str, str, object, object)  # symbol, timeframe, ChartBars|None, stats|None

    def __init__(self, symbol, timeframe, want_stats, parent=None):
        super().__init__(parent)
        self._symbol = symbol
        self._timeframe = timeframe
        self._want_stats = want_stats

    def run(self):
        from app.chart_data import fetch_detail_bars, fetch_key_stats

        bars = fetch_detail_bars(self._symbol, self._timeframe)
        stats = fetch_key_stats(self._symbol) if self._want_stats else None
        self.detail_ready.emit(self._symbol, self._timeframe, bars, stats)


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(theme.hint_label_style())
    label.setWordWrap(True)
    return label


class SearchTab(QWidget):
    def __init__(self, portfolio_tab, parent=None):
        super().__init__(parent)
        self._portfolio_tab = portfolio_tab

        self._search_thread = None
        self._queued_query = None
        self._active_query = None

        self._detail_thread = None
        self._queued_request = None      # (symbol, timeframe, want_stats)
        self._detail_request = (None, None)  # (symbol, timeframe) currently wanted
        self._detail_symbol = None
        self._detail_timeframe = DEFAULT_TIMEFRAME
        self._detail_bars = None
        self._detail_stats = None

        # Debounce keystrokes so we search once the user pauses, not per letter.
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(350)
        self._search_timer.timeout.connect(self._run_search)

        self._build_ui()

    # --- UI ---------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("⌕ Find a stock")
        title.setStyleSheet(theme.title_label_style())
        header.addWidget(title)
        header.addWidget(_hint("Search by company name or ticker — no symbol memorizing needed."))
        header.addStretch()
        root.addLayout(header)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Try \"apple\", \"nvidia\", or a ticker like TSLA…")
        self.search_input.setClearButtonEnabled(True)
        search_font = QFont(theme.FONT_FAMILY)
        search_font.setPointSize(15)
        self.search_input.setFont(search_font)
        self.search_input.textChanged.connect(self._on_query_changed)
        self.search_input.returnPressed.connect(self._run_search)
        root.addWidget(self.search_input)

        self.result_status = QLabel("")
        self.result_status.setStyleSheet(theme.hint_label_style())
        root.addWidget(self.result_status)

        self.results_table = QTableWidget(0, len(RESULT_COLUMNS))
        self.results_table.setHorizontalHeaderLabels(RESULT_COLUMNS)
        hh = self.results_table.horizontalHeader()
        for col in range(len(RESULT_COLUMNS)):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(RES_COL_COMPANY, QHeaderView.Stretch)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setWordWrap(False)
        self.results_table.itemSelectionChanged.connect(self._on_result_selected)
        root.addWidget(self.results_table, stretch=2)

        # Big friendly empty state until the first search lands.
        self.empty_state = QLabel(
            "⌕  Search the whole market.\n\n"
            "Type a company name — \"apple\", \"costco\", \"palantir\" —\n"
            "or a ticker if you know it. Pick a result to get the full chart\n"
            "and add it to your watchlist in one click."
        )
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setStyleSheet(theme.hint_label_style() + " font-size: 14px;")
        root.addWidget(self.empty_state, stretch=2)

        # --- Detail panel: header row + the full Charts-style detail chart ---
        self.detail_panel = QWidget()
        panel_layout = QVBoxLayout(self.detail_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(6)

        detail_header = QHBoxLayout()
        self.detail_title = QLabel("")
        self.detail_title.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {theme.TEXT}; background: transparent;"
        )
        detail_header.addWidget(self.detail_title)
        self.detail_subtitle = QLabel("")
        self.detail_subtitle.setStyleSheet(theme.hint_label_style())
        detail_header.addWidget(self.detail_subtitle)
        detail_header.addStretch()
        self.detail_price = QLabel("")
        self.detail_price.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {theme.TEXT}; background: transparent;"
        )
        detail_header.addWidget(self.detail_price)
        self.detail_change = QLabel("")
        self.detail_change.setStyleSheet(f"color: {theme.MUTED}; background: transparent;")
        detail_header.addWidget(self.detail_change)
        self.watch_btn = QPushButton("＋ Watch")
        self.watch_btn.setProperty("primary", True)
        self.watch_btn.setToolTip(
            "Add this stock to your watchlist. The bot starts tracking it for\n"
            "buy/sell signals right away — no saving needed."
        )
        self.watch_btn.clicked.connect(self._on_watch_clicked)
        detail_header.addWidget(self.watch_btn)
        panel_layout.addLayout(detail_header)

        # The same widget the Charts tab uses when you double-click a card:
        # timeframe row (1m…5Y), line/candles toggle, drag-to-pan, wheel/pinch
        # zoom, crosshair with OHLCV, time axis, volume pane, key stats.
        self.detail_chart = DetailChartWidget()
        # There's no grid behind this view, and the header above already names
        # the stock — hide the widget's own back button and title.
        self.detail_chart.back_btn.hide()
        self.detail_chart.title_label.hide()
        self.detail_chart.timeframeChanged.connect(self._on_timeframe_changed)
        panel_layout.addWidget(self.detail_chart, stretch=1)

        root.addWidget(self.detail_panel, stretch=5)
        self.detail_panel.hide()

    # --- search flow --------------------------------------------------------

    def _on_query_changed(self, text):
        if len(text.strip()) < 2:
            self._search_timer.stop()
            self.result_status.setText("")
            return
        self._search_timer.start()

    def _run_search(self):
        query = self.search_input.text().strip()
        if len(query) < 2:
            return
        if query == self._active_query:
            return
        if self._search_thread is not None and self._search_thread.isRunning():
            # One lookup at a time; remember the newest query and chase it
            # when the in-flight one finishes.
            self._queued_query = query
            return
        self._start_search(query)

    def _start_search(self, query):
        self._queued_query = None
        self._active_query = query
        self.result_status.setText(f"Searching for \"{query}\"…")
        self._search_thread = SearchThread(query, self)
        self._search_thread.results_ready.connect(self._on_results)
        self._search_thread.search_failed.connect(self._on_search_failed)
        self._search_thread.finished.connect(self._run_queued_search)
        self._search_thread.start()

    def _run_queued_search(self):
        if self._queued_query and self._queued_query != self._active_query:
            self._start_search(self._queued_query)

    def _on_results(self, query, quotes):
        if query != self._active_query:
            return  # stale response from an older keystroke
        current = self.search_input.text().strip()
        if len(current) >= 2 and current != query:
            return  # user kept typing; the queued search will repaint

        self.results_table.setRowCount(0)
        for q in quotes:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)
            symbol_item = QTableWidgetItem(q["symbol"])
            f = QFont()
            f.setBold(True)
            symbol_item.setFont(f)
            self.results_table.setItem(row, RES_COL_SYMBOL, symbol_item)
            self.results_table.setItem(
                row, RES_COL_COMPANY,
                QTableWidgetItem(q.get("longname") or q.get("shortname") or "—"),
            )
            self.results_table.setItem(row, RES_COL_EXCHANGE, QTableWidgetItem(q.get("exchDisp") or "—"))
            self.results_table.setItem(row, RES_COL_TYPE, QTableWidgetItem(q.get("typeDisp") or "—"))
            self.results_table.setItem(row, RES_COL_SECTOR, QTableWidgetItem(q.get("sector") or "—"))

        self.empty_state.hide()
        if quotes:
            self.result_status.setText(f"{len(quotes)} match(es) for \"{query}\" — click one to preview it.")
        else:
            self.result_status.setText(f"No stocks or ETFs found for \"{query}\". Try a different spelling.")

    def _on_search_failed(self, query, message):
        if query != self._active_query:
            return
        self.result_status.setText(f"Search failed — {message}")

    # --- detail flow ----------------------------------------------------------

    def _on_result_selected(self):
        rows = {idx.row() for idx in self.results_table.selectedIndexes()}
        if not rows:
            return
        row = rows.pop()
        symbol_item = self.results_table.item(row, RES_COL_SYMBOL)
        company_item = self.results_table.item(row, RES_COL_COMPANY)
        exchange_item = self.results_table.item(row, RES_COL_EXCHANGE)
        sector_item = self.results_table.item(row, RES_COL_SECTOR)
        if symbol_item is None:
            return
        symbol = symbol_item.text()
        if symbol == self._detail_symbol:
            return

        self._detail_symbol = symbol
        self._detail_bars = None
        self._detail_stats = None

        self.detail_title.setText(symbol)
        pieces = [
            company_item.text() if company_item else "",
            exchange_item.text() if exchange_item else "",
        ]
        if sector_item and sector_item.text() != "—":
            pieces.append(sector_item.text())
        self.detail_subtitle.setText("  ·  ".join(p for p in pieces if p and p != "—"))
        self._set_price_header(None)
        self._update_watch_button()

        self.detail_chart.set_symbol(symbol)
        self.detail_chart.set_timeframe_kind(TIMEFRAMES[self._detail_timeframe]["kind"])
        self.detail_chart.set_loading()
        self.detail_panel.show()

        self._request_detail(symbol, self._detail_timeframe, want_stats=True)

    def _on_timeframe_changed(self, timeframe):
        self._detail_timeframe = timeframe
        self.detail_chart.set_timeframe_kind(TIMEFRAMES[timeframe]["kind"])
        self.detail_chart.set_loading()
        if self._detail_symbol:
            # Stats are per-symbol, not per-timeframe; only refetch if we never
            # got them (e.g. the first fetch failed).
            self._request_detail(
                self._detail_symbol, timeframe, want_stats=self._detail_stats is None
            )

    def _request_detail(self, symbol, timeframe, want_stats):
        self._detail_request = (symbol, timeframe)
        if self._detail_thread is not None and self._detail_thread.isRunning():
            self._queued_request = (symbol, timeframe, want_stats)
            return
        self._start_detail_fetch(symbol, timeframe, want_stats)

    def _start_detail_fetch(self, symbol, timeframe, want_stats):
        self._queued_request = None
        self._detail_thread = DetailThread(symbol, timeframe, want_stats, self)
        self._detail_thread.detail_ready.connect(self._on_detail)
        self._detail_thread.finished.connect(self._run_queued_detail)
        self._detail_thread.start()

    def _run_queued_detail(self):
        if self._queued_request is None:
            return
        symbol, timeframe, want_stats = self._queued_request
        self._queued_request = None
        # Only chase the queued fetch if it's still what's on display.
        if (symbol, timeframe) == self._detail_request:
            self._start_detail_fetch(symbol, timeframe, want_stats)

    def _on_detail(self, symbol, timeframe, bars, stats):
        if (symbol, timeframe) != self._detail_request:
            return  # stale fetch; a newer request is on its way

        if stats is not None:
            self._detail_stats = stats

        if bars is None:
            self._detail_bars = None
            self.detail_chart.set_error("No price data")
            self._set_price_header(None)
            return

        self._detail_bars = bars
        self.detail_chart.set_data(bars, self._detail_stats)
        self._set_price_header(bars)

    def _set_price_header(self, bars):
        price = getattr(bars, "price", None)
        if price is None:
            self.detail_price.setText("—" if bars is not None else "")
            self.detail_change.setText("")
            return
        self.detail_price.setText(f"{price:,.2f}")

        change_pct = getattr(bars, "change_pct", None)
        change_amt = getattr(bars, "change_amt", None)
        if change_pct is None:
            self.detail_change.setText("")
            return
        color = theme.BUY if change_pct >= 0 else theme.SELL
        sign = "+" if change_pct >= 0 else ""
        amt_sign = "+" if (change_amt or 0) >= 0 else ""
        amt_text = f"{amt_sign}${change_amt:,.2f}" if change_amt is not None else ""
        self.detail_change.setText(f"{sign}{change_pct:.2f}% ({amt_text}) today")
        self.detail_change.setStyleSheet(f"color: {color}; background: transparent;")

    # --- watchlist hand-off -----------------------------------------------------

    def _update_watch_button(self):
        if self._detail_symbol and self._portfolio_tab.is_watching(self._detail_symbol):
            self.watch_btn.setText("✓ Watching")
            self.watch_btn.setEnabled(False)
        else:
            self.watch_btn.setText("＋ Watch")
            self.watch_btn.setEnabled(True)

    def _on_watch_clicked(self):
        if not self._detail_symbol:
            return
        price = getattr(self._detail_bars, "price", None)
        intraday_pct = getattr(self._detail_bars, "change_pct", None)
        self._portfolio_tab.add_watch_symbol(self._detail_symbol, price, intraday_pct)
        self._update_watch_button()

    # --- lifecycle ------------------------------------------------------------

    def shutdown(self):
        for thread in (self._search_thread, self._detail_thread):
            if thread is not None and thread.isRunning():
                thread.wait(2000)
