import datetime
import threading

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.chart_data import DEFAULT_TIMEFRAME, TIMEFRAME_ORDER, TIMEFRAMES, fetch_bars, fetch_key_stats
from app.storage import load_state, watchlist_symbols
from app.ui import theme
from app.ui.compare_widget import CompareWidget
from app.ui.detail_chart import DetailChartWidget
from app.ui.mini_chart import MiniChartWidget
from app.ui.segmented_toggle import SegmentedToggle

_CARD_WIDTH = 240  # approx MiniChartWidget width incl. grid spacing, used for column count


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(theme.hint_label_style())
    label.setWordWrap(True)
    return label


class ChartRefreshThread(QThread):
    bars_ready = Signal(str, object)
    bars_failed = Signal(str, str)
    stats_ready = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._running_event = threading.Event()  # cleared = paused; gates whether a cycle fetches
        self._lock = threading.Lock()
        self._mode = "grid"  # "grid" | "detail"
        self._grid_symbols = []
        self._grid_timeframe = DEFAULT_TIMEFRAME
        self._detail_symbol = None
        self._detail_timeframe = DEFAULT_TIMEFRAME
        # Bumped on every configure_* call so an in-flight cycle (blocked on
        # network I/O under a stale snapshot) can notice it's been superseded
        # by a navigation change and stop emitting before it lands in the
        # wrong view (e.g. detail-timeframe bars landing on a grid card).
        self._generation = 0

    def configure_grid(self, symbols, timeframe):
        with self._lock:
            self._mode = "grid"
            self._grid_symbols = list(symbols)
            self._grid_timeframe = timeframe
            self._generation += 1

    def configure_detail(self, symbol, timeframe):
        with self._lock:
            self._mode = "detail"
            self._detail_symbol = symbol
            self._detail_timeframe = timeframe
            self._generation += 1

    def _current_generation(self):
        with self._lock:
            return self._generation

    def resume(self):
        self._running_event.set()

    def pause(self):
        self._running_event.clear()

    def check_now(self):
        self._wake_event.set()

    def stop(self):
        self._stop_event.set()
        self._wake_event.set()

    def run(self):
        while not self._stop_event.is_set():
            if self._running_event.is_set():
                try:
                    self._run_cycle()
                except Exception:  # noqa: BLE001 - keep the refresh loop alive
                    pass
            self._wake_event.wait(timeout=45)
            self._wake_event.clear()

    def _run_cycle(self):
        with self._lock:
            generation = self._generation
            mode = self._mode
            grid_symbols = list(self._grid_symbols)
            grid_timeframe = self._grid_timeframe
            detail_symbol = self._detail_symbol
            detail_timeframe = self._detail_timeframe

        if mode == "grid":
            for symbol in grid_symbols:
                if self._stop_event.is_set() or self._current_generation() != generation:
                    return
                try:
                    bars = fetch_bars(symbol, grid_timeframe)
                except Exception as exc:  # noqa: BLE001 - one bad symbol can't kill the batch
                    if self._current_generation() == generation:
                        self.bars_failed.emit(symbol, str(exc))
                    continue
                if self._current_generation() != generation:
                    return
                if bars is None:
                    self.bars_failed.emit(symbol, "No data available")
                else:
                    self.bars_ready.emit(symbol, bars)
        elif mode == "detail" and detail_symbol:
            try:
                bars = fetch_bars(detail_symbol, detail_timeframe)
            except Exception as exc:  # noqa: BLE001
                bars = None
                error = str(exc)
            else:
                error = "No data available"

            if self._current_generation() != generation:
                return
            if bars is None:
                self.bars_failed.emit(detail_symbol, error)
            else:
                self.bars_ready.emit(detail_symbol, bars)

            try:
                stats = fetch_key_stats(detail_symbol)
            except Exception:  # noqa: BLE001
                stats = None

            if self._current_generation() != generation:
                return
            self.stats_ready.emit(detail_symbol, stats)


class ChartsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self._mini_charts = {}
        self._watchlist = []
        self._grid_card_status = {}
        self._grid_cycle_responses = set()
        self._grid_chart_type = "line"
        self._grid_timeframe = DEFAULT_TIMEFRAME

        self._detail_symbol = None
        self._detail_timeframe = DEFAULT_TIMEFRAME
        self._detail_chart_type = "candlestick"
        self._detail_bars_cache = None
        self._detail_stats_cache = None

        # Which mode the background thread is currently configured for -- used to
        # route bars_ready/bars_failed (which carry only a symbol) to the right widget.
        self._fetch_mode = "grid"

        self._refresh_thread = ChartRefreshThread()
        self._refresh_thread.bars_ready.connect(self._on_bars_ready)
        self._refresh_thread.bars_failed.connect(self._on_bars_failed)
        self._refresh_thread.stats_ready.connect(self._on_stats_ready)
        self._refresh_thread.start()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.stack = QStackedWidget()
        self.grid_page = self._build_grid_page()
        self.detail_chart = DetailChartWidget()
        self.detail_chart.backRequested.connect(self._on_back_requested)
        self.detail_chart.chartTypeChanged.connect(self._on_detail_chart_type_changed)
        self.detail_chart.timeframeChanged.connect(self._on_detail_timeframe_changed)
        self.compare_page = CompareWidget()
        self.compare_page.backRequested.connect(self._on_back_requested)
        self.stack.addWidget(self.grid_page)     # index 0
        self.stack.addWidget(self.detail_chart)  # index 1
        self.stack.addWidget(self.compare_page)  # index 2
        root.addWidget(self.stack)

        self._escape_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._escape_shortcut.activated.connect(self._on_escape)

        self._rebuild_grid()
        self._refresh_thread.configure_grid(self._watchlist, self._grid_timeframe)

    def _build_grid_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("▲ Charts")
        title.setStyleSheet(theme.title_label_style())
        header.addWidget(title)
        header.addWidget(
            _hint("Live mini-charts for your watchlist. Double-click a card for the full view.")
        )
        header.addStretch()
        layout.addLayout(header)

        controls = QHBoxLayout()
        self._grid_type_toggle = SegmentedToggle([("line", "Line"), ("candlestick", "Candles")], active="line")
        self._grid_type_toggle.toggled.connect(self._on_grid_chart_type_toggled)
        controls.addWidget(self._grid_type_toggle)

        controls.addSpacing(16)

        self._grid_timeframe_group = QButtonGroup(self)
        self._grid_timeframe_group.setExclusive(True)
        self._grid_timeframe_buttons = {}
        for tf in TIMEFRAME_ORDER:
            btn = QPushButton(tf)
            btn.setObjectName("toggleBtn")
            btn.setCheckable(True)
            if tf == DEFAULT_TIMEFRAME:
                btn.setChecked(True)
            self._grid_timeframe_group.addButton(btn)
            self._grid_timeframe_buttons[tf] = btn
            controls.addWidget(btn)
        self._grid_timeframe_group.buttonClicked.connect(self._on_grid_timeframe_clicked)

        controls.addStretch()

        compare_btn = QPushButton("◇ Compare")
        compare_btn.setToolTip("Put two stocks side by side: overlaid performance and head-to-head stats.")
        compare_btn.clicked.connect(self._on_compare_clicked)
        controls.addWidget(compare_btn)

        layout.addLayout(controls)

        self._grid_updated_label = QLabel("")
        self._grid_updated_label.setStyleSheet(theme.hint_label_style())
        layout.addWidget(self._grid_updated_label)

        self.empty_state = QLabel(
            "▲  Nothing to chart yet.\n\n"
            "Add stocks to watch in the Portfolio tab, "
            "and they'll show up here as live mini-charts."
        )
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setStyleSheet(
            theme.hint_label_style() + " font-size: 14px; line-height: 22px;"
        )
        layout.addWidget(self.empty_state, stretch=1)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QScrollArea.NoFrame)
        self._grid_container = QWidget()
        self.grid_layout = QGridLayout(self._grid_container)
        self.grid_layout.setSpacing(14)
        self.grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll_area.setWidget(self._grid_container)
        layout.addWidget(self.scroll_area, stretch=1)

        return page

    # --- grid population / layout -----------------------------------------

    def _load_watchlist(self):
        state = load_state()
        seen = []
        for symbol in watchlist_symbols(state):
            if symbol not in seen:
                seen.append(symbol)
        return seen

    def _rebuild_grid(self):
        self._watchlist = self._load_watchlist()

        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
        for card in self._mini_charts.values():
            card.deleteLater()
        self._mini_charts = {}
        self._grid_card_status = {}
        self._grid_cycle_responses = set()

        has_symbols = bool(self._watchlist)
        self.empty_state.setVisible(not has_symbols)
        self.scroll_area.setVisible(has_symbols)

        for symbol in self._watchlist:
            card = MiniChartWidget(symbol)
            card.set_chart_type(self._grid_chart_type)
            card.doubleClicked.connect(self._on_card_double_clicked)
            self._mini_charts[symbol] = card
            self._grid_card_status[symbol] = "empty"

        self._reflow_grid()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reflow_grid()

    def _reflow_grid(self):
        if not self._mini_charts:
            return
        available = self.scroll_area.viewport().width() or self.width()
        columns = max(1, available // _CARD_WIDTH)
        for i, symbol in enumerate(self._watchlist):
            card = self._mini_charts.get(symbol)
            if card is None:
                continue
            row, col = divmod(i, columns)
            self.grid_layout.addWidget(card, row, col)

    # --- grid controls -------------------------------------------------------

    def _on_grid_chart_type_toggled(self, chart_type):
        self._grid_chart_type = chart_type
        for card in self._mini_charts.values():
            card.set_chart_type(chart_type)

    def _on_grid_timeframe_clicked(self, btn):
        timeframe = btn.text()
        self._grid_timeframe = timeframe
        self._grid_cycle_responses = set()
        for symbol, card in self._mini_charts.items():
            card.set_loading()
            self._grid_card_status[symbol] = "loading"
        self._fetch_mode = "grid"
        self._refresh_thread.configure_grid(list(self._mini_charts.keys()), timeframe)
        self._refresh_thread.check_now()

    # --- grid <-> detail navigation ------------------------------------------

    def _on_card_double_clicked(self, symbol):
        self._detail_symbol = symbol
        self._detail_bars_cache = None
        self._detail_stats_cache = None
        self.detail_chart.set_symbol(symbol)
        kind = TIMEFRAMES[self._detail_timeframe]["kind"]
        self.detail_chart.set_timeframe_kind(kind)
        self.detail_chart.set_loading()
        self.stack.setCurrentIndex(1)

        self._fetch_mode = "detail"
        self._refresh_thread.configure_detail(symbol, self._detail_timeframe)
        self._refresh_thread.check_now()

    def _on_back_requested(self):
        self.stack.setCurrentIndex(0)
        self._fetch_mode = "grid"
        self._refresh_thread.resume()
        # No forced re-fetch -- the grid keeps whatever it already had.
        self._refresh_thread.configure_grid(list(self._mini_charts.keys()), self._grid_timeframe)

    def _on_compare_clicked(self):
        # The compare page fetches on its own thread; pause the grid's
        # 45-second refresh loop so the two don't compete for the network.
        self._refresh_thread.pause()
        state = load_state()
        universe = sorted({h["symbol"] for h in state.get("holdings", [])} | set(watchlist_symbols(state)))
        self.stack.setCurrentIndex(2)
        self.compare_page.set_universe(universe)

    def _on_escape(self):
        if self.stack.currentIndex() in (1, 2):
            self._on_back_requested()

    # --- detail controls -------------------------------------------------------

    def _on_detail_chart_type_changed(self, chart_type):
        # DetailChartWidget already re-renders itself on a type change; only
        # re-fetching (timeframe) needs new bars, per product spec.
        self._detail_chart_type = chart_type

    def _on_detail_timeframe_changed(self, timeframe):
        self._detail_timeframe = timeframe
        self._detail_bars_cache = None
        self._detail_stats_cache = None
        kind = TIMEFRAMES[timeframe]["kind"]
        self.detail_chart.set_timeframe_kind(kind)
        self.detail_chart.set_loading()

        if self._detail_symbol:
            self._fetch_mode = "detail"
            self._refresh_thread.configure_detail(self._detail_symbol, timeframe)
            self._refresh_thread.check_now()

    # --- background thread callbacks -----------------------------------------

    def _on_bars_ready(self, symbol, bars):
        if self._fetch_mode == "detail" and symbol == self._detail_symbol:
            self._detail_bars_cache = bars
            self.detail_chart.set_data(bars, self._detail_stats_cache)
            return

        card = self._mini_charts.get(symbol)
        if card is None:
            return
        card.set_data(bars)
        self._grid_card_status[symbol] = "data"
        self._note_grid_response(symbol)

    def _on_bars_failed(self, symbol, message):
        if self._fetch_mode == "detail" and symbol == self._detail_symbol:
            self.detail_chart.set_error(message)
            return

        card = self._mini_charts.get(symbol)
        if card is None:
            return
        card.set_error(message)
        self._grid_card_status[symbol] = "error"
        self._note_grid_response(symbol)

    def _on_stats_ready(self, symbol, stats):
        if self._fetch_mode != "detail" or symbol != self._detail_symbol:
            return
        self._detail_stats_cache = stats
        # Only re-render once bars have actually arrived, so a stats response
        # that lands before bars doesn't clobber the loading/error placeholder.
        if self._detail_bars_cache is not None:
            self.detail_chart.set_data(self._detail_bars_cache, stats)

    def _note_grid_response(self, symbol):
        self._grid_cycle_responses.add(symbol)
        if self._mini_charts and self._grid_cycle_responses >= set(self._mini_charts.keys()):
            self._grid_cycle_responses = set()
            now = datetime.datetime.now().strftime("%H:%M:%S")
            self._grid_updated_label.setText(f"Last updated {now}")

    # --- lifecycle -------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)

        new_watchlist = self._load_watchlist()
        if new_watchlist != self._watchlist:
            self._rebuild_grid()
            if self._fetch_mode == "grid":
                self._refresh_thread.configure_grid(self._watchlist, self._grid_timeframe)

        for symbol, card in self._mini_charts.items():
            if self._grid_card_status.get(symbol) in ("empty", "loading"):
                card.set_loading()
                self._grid_card_status[symbol] = "loading"

        # The compare page owns its own fetch thread; keep the grid loop
        # paused while it's the active page.
        if self.stack.currentIndex() != 2:
            self._refresh_thread.resume()
            self._refresh_thread.check_now()

    def hideEvent(self, event):
        super().hideEvent(event)
        self._refresh_thread.pause()

    def shutdown(self):
        self.compare_page.shutdown()
        self._refresh_thread.stop()
        self._refresh_thread.wait(5000)
