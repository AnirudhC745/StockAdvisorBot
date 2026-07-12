"""Dialog showing suggested tickers the user can tick to add to their watchlist."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.ui import theme

COLUMNS = ["Add", "Symbol", "Company", "Price", "Today", "Why it's interesting"]


class SuggestDialog(QDialog):
    def __init__(self, suggestions: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Stocks worth watching")
        self.resize(760, 460)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "Here's what's moving in the market right now. Tick the ones you find interesting "
            "and I'll add them to your watchlist — you'll then get buy/sell signals for them. "
            "A suggestion is not a recommendation to buy!"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(theme.hint_label_style())
        layout.addWidget(intro)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)

        bold = QFont()
        bold.setBold(True)
        for suggestion in suggestions:
            row = self.table.rowCount()
            self.table.insertRow(row)

            check_item = QTableWidgetItem()
            check_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check_item.setCheckState(Qt.Unchecked)
            self.table.setItem(row, 0, check_item)

            symbol_item = QTableWidgetItem(suggestion["symbol"])
            symbol_item.setFont(bold)
            self.table.setItem(row, 1, symbol_item)

            self.table.setItem(row, 2, QTableWidgetItem(suggestion["name"]))
            self.table.setItem(row, 3, QTableWidgetItem(f"${suggestion['price']:,.2f}"))

            change = suggestion["change_pct"]
            change_item = QTableWidgetItem(f"{change:+.1f}%")
            change_item.setForeground(QColor(theme.BUY if change >= 0 else theme.SELL))
            change_item.setFont(bold)
            self.table.setItem(row, 4, change_item)

            why_item = QTableWidgetItem(suggestion["category"])
            why_item.setToolTip(suggestion["reason"])
            self.table.setItem(row, 5, why_item)
        layout.addWidget(self.table)

        # Toggle checkbox when any cell in the row is clicked (easier for beginners
        # than hitting the small checkbox exactly).
        self.table.cellClicked.connect(self._toggle_row)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel_btn = QPushButton("No Thanks")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        add_btn = QPushButton("Add Ticked to Watchlist")
        add_btn.setProperty("primary", True)
        add_btn.clicked.connect(self.accept)
        buttons.addWidget(add_btn)
        layout.addLayout(buttons)

    def _toggle_row(self, row, column):
        if column == 0:
            return  # the checkbox itself already handles its own clicks
        item = self.table.item(row, 0)
        item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)

    def selected_symbols(self) -> list[str]:
        symbols = []
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).checkState() == Qt.Checked:
                symbols.append(self.table.item(row, 1).text())
        return symbols
