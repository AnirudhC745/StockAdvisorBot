from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.ollama_manager import ollama_manager
from app.poller import PollerThread
from app.ui import theme
from app.ui.alerts_tab import AlertsTab
from app.ui.backtest_tab import BacktestTab
from app.ui.charts_tab import ChartsTab
from app.ui.discover_tab import DiscoverTab
from app.ui.news_tab import NewsTab
from app.ui.portfolio_tab import PortfolioTab
from app.ui.screener_tab import ScreenerTab
from app.ui.search_tab import SearchTab
from app.ui.settings_tab import SettingsTab


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Stonks")
        self.resize(980, 660)
        self.setMinimumSize(760, 520)

        self.poller_thread = PollerThread()

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # --- Header: brand + live status + check now ---
        header = QHBoxLayout()
        title = QLabel("▲ Stonks")
        title.setStyleSheet("font-size: 22px; font-weight: 800; background: transparent;")
        header.addWidget(title)

        subtitle = QLabel("Your buy & sell signal assistant")
        subtitle.setStyleSheet(theme.hint_label_style())
        header.addWidget(subtitle)
        header.addStretch()

        self.status_label = QLabel("Starting up…")
        self.status_label.setStyleSheet(theme.hint_label_style())
        header.addWidget(self.status_label)

        check_now_btn = QPushButton("Check Now")
        check_now_btn.setProperty("primary", True)
        check_now_btn.setToolTip("Check all your stocks right now instead of waiting for the next scheduled check.")
        check_now_btn.clicked.connect(self.poller_thread.check_now)
        header.addWidget(check_now_btn)
        root.addLayout(header)

        # --- Tabs ---
        tabs = theme.EvenTabWidget()
        self.portfolio_tab = PortfolioTab()
        # Search hands picked stocks to the Portfolio tab's watchlist directly.
        self.search_tab = SearchTab(self.portfolio_tab)
        self.charts_tab = ChartsTab()
        self.news_tab = NewsTab()
        self.alerts_tab = AlertsTab(self.poller_thread)
        # Discover feeds picked stocks into the Portfolio watchlist directly.
        self.discover_tab = DiscoverTab(self.portfolio_tab)
        # Screener adds picks to the watchlist and can jump to Charts/News.
        self.screener_tab = ScreenerTab(self.portfolio_tab)
        self.backtest_tab = BacktestTab()
        self.settings_tab = SettingsTab()
        tabs.addTab(self.portfolio_tab, "▣  Portfolio")
        tabs.addTab(self.search_tab, "⌕  Search")
        tabs.addTab(self.screener_tab, "▤  Screener")
        tabs.addTab(self.charts_tab, "▲  Charts")
        tabs.addTab(self.news_tab, "◉  News")
        tabs.addTab(self.discover_tab, "◎  Discover")
        tabs.addTab(self.alerts_tab, "◈  Signals")
        tabs.addTab(self.backtest_tab, "⧗  Backtest")
        tabs.addTab(self.settings_tab, "⚙  Settings")
        root.addWidget(tabs)
        self._tabs = tabs

        self.screener_tab.openChartRequested.connect(self._open_symbol_in_charts)
        self.screener_tab.openNewsRequested.connect(self._scan_symbol_news)

        self.setCentralWidget(central)

        self.poller_thread.status_message.connect(self.status_label.setText)
        # News-engine BUY/SELLs and market-wide discoveries also flow into the
        # unified Signals feed.
        self.news_tab._scan_thread.signal_alerted.connect(self.alerts_tab.add_news_signal)
        self.discover_tab._thread.discovered.connect(self.alerts_tab.add_news_signal)
        self.poller_thread.start()

    def _open_symbol_in_charts(self, symbol: str):
        """Jump from the Screener to the Charts tab's detail view."""
        self._tabs.setCurrentWidget(self.charts_tab)
        self.charts_tab._on_card_double_clicked(symbol)

    def _scan_symbol_news(self, symbol: str):
        """Jump from the Screener to News: make sure the symbol is watched
        (the news engine scans the watchlist), then kick a scan."""
        self.portfolio_tab.add_watch_symbol(symbol)
        self._tabs.setCurrentWidget(self.news_tab)
        self.news_tab._on_scan_now()

    def closeEvent(self, event):
        self.portfolio_tab.shutdown()
        self.search_tab.shutdown()
        self.charts_tab.shutdown()
        self.news_tab.shutdown()
        self.discover_tab.shutdown()
        self.screener_tab.shutdown()
        self.backtest_tab.shutdown()
        self.poller_thread.stop()
        self.poller_thread.wait(5000)
        ollama_manager.stop_owned()
        super().closeEvent(event)
