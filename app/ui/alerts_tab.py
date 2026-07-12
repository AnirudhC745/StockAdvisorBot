from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.storage import load_state, save_state
from app.ui import theme

COLUMNS = ["Time", "Stock", "Suggestion", "Why (strategy)", "Details"]
BUY_COLOR = QColor(theme.BUY)
SELL_COLOR = QColor(theme.SELL)


class AlertsTab(QWidget):
    def __init__(self, poller_thread, parent=None):
        super().__init__(parent)
        self.poller_thread = poller_thread
        self._build_ui()
        self.reload_from_state()

        self.poller_thread.alert_triggered.connect(self._on_alert_triggered)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        intro = QLabel(
            "The bot checks your stocks on a schedule and lists its buy/sell suggestions here. "
            "You'll also get a Mac notification the moment one appears."
        )
        intro.setStyleSheet(theme.hint_label_style())
        intro.setWordWrap(True)

        controls = QHBoxLayout()
        controls.addWidget(intro, stretch=1)
        clear_btn = QPushButton("Clear History")
        clear_btn.setProperty("danger", True)
        clear_btn.clicked.connect(self._clear_history)
        controls.addWidget(clear_btn, alignment=Qt.AlignTop)
        layout.addLayout(controls)

        # Empty state, shown until the first signal exists
        self.empty_state = QLabel(
            "◈  No signals yet.\n\n"
            "1. Add stocks you own or want to watch in the Portfolio tab\n"
            "2. Press \"Check Now\" up top (or just wait — the bot checks automatically)"
        )
        self.empty_state.setAlignment(Qt.AlignCenter)
        self.empty_state.setStyleSheet(
            theme.hint_label_style() + " font-size: 14px; line-height: 22px;"
        )
        layout.addWidget(self.empty_state, stretch=1)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        header = self.table.horizontalHeader()
        for col in range(4):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table, stretch=1)

        self._update_empty_state()

    def _update_empty_state(self):
        has_rows = self.table.rowCount() > 0
        self.table.setVisible(has_rows)
        self.empty_state.setVisible(not has_rows)

    def reload_from_state(self):
        state = load_state()
        self.table.setRowCount(0)
        for alert in state.get("alert_history", []):
            self._insert_alert_row(alert)
        self._update_empty_state()

    def _insert_alert_row(self, alert: dict):
        row = 0
        self.table.insertRow(row)
        action = alert["action"]
        suggestion = "▲ BUY" if action == "BUY" else "▼ SELL"
        values = [
            alert["timestamp"].replace("T", "  "),
            alert["symbol"],
            suggestion,
            alert.get("strategy_label", alert["strategy"]),
            alert["message"],
        ]
        color = BUY_COLOR if action == "BUY" else SELL_COLOR
        for col, value in enumerate(values):
            item = QTableWidgetItem(value)
            if col in (1, 2):  # stock + suggestion stand out
                font = QFont()
                font.setBold(True)
                item.setFont(font)
                item.setForeground(color)
            self.table.setItem(row, col, item)
        self._update_empty_state()

    def _on_alert_triggered(self, alert: dict):
        self._insert_alert_row(alert)

    def add_news_signal(self, record: dict):
        """Surface a news-engine BUY/SELL in this unified signal feed."""
        ts = str(record.get("timestamp", "")).replace("T", "  ")[:19]
        self._insert_alert_row(
            {
                "timestamp": ts,
                "symbol": record.get("symbol", ""),
                "action": record.get("signal", ""),
                "strategy": "news",
                "strategy_label": f"News · {record.get('event_type', 'News')}",
                "message": record.get("headline", ""),
            }
        )

    def _clear_history(self):
        confirm = QMessageBox.question(
            self, "Clear History", "Clear all signal history? This can't be undone."
        )
        if confirm != QMessageBox.Yes:
            return
        state = load_state()
        state["alert_history"] = []
        save_state(state)
        self.table.setRowCount(0)
        self._update_empty_state()
