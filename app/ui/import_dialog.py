"""Review dialog for holdings extracted from a portfolio screenshot."""

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.ui import theme


class ImportReviewDialog(QDialog):
    def __init__(self, holdings: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review imported stocks")
        self.resize(520, 420)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "Here's what I could read from your screenshot. Double-check the numbers "
            "(screenshots can be misread!), edit anything that's wrong, then press Import. "
            "A blank Shares cell means I couldn't read that number — please fill it in."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(theme.hint_label_style())
        layout.addWidget(intro)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Symbol", "Shares", "Avg Cost ($)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        # Tall enough for the app's styled QLineEdit (7px vertical padding) to
        # render its inline cell editor without clipping the text being typed.
        self.table.verticalHeader().setDefaultSectionSize(40)
        for holding in holdings:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(holding["symbol"]))
            shares_text = f"{holding['shares']:g}" if holding["shares"] > 0 else ""
            self.table.setItem(row, 1, QTableWidgetItem(shares_text))
            self.table.setItem(row, 2, QTableWidgetItem(f"{holding['avg_cost']:g}"))
        layout.addWidget(self.table)

        buttons = QHBoxLayout()
        remove_btn = QPushButton("Remove Selected")
        remove_btn.setProperty("danger", True)
        remove_btn.clicked.connect(self._remove_selected)
        buttons.addWidget(remove_btn)
        buttons.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        import_btn = QPushButton("Import These Stocks")
        import_btn.setProperty("primary", True)
        import_btn.clicked.connect(self._try_accept)
        buttons.addWidget(import_btn)
        layout.addLayout(buttons)

        self._holdings: list[dict] = []

    def _remove_selected(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)

    def _try_accept(self):
        """Validate every row before closing so a blank/bad cell blocks with a
        message instead of silently dropping that stock from the import."""
        result = []
        problem_rows = []
        for row in range(self.table.rowCount()):
            symbol_item = self.table.item(row, 0)
            shares_item = self.table.item(row, 1)
            cost_item = self.table.item(row, 2)
            symbol = (symbol_item.text() if symbol_item else "").strip().upper()
            if not symbol:
                continue

            shares_text = (shares_item.text() if shares_item else "").strip()
            cost_text = (cost_item.text() if cost_item else "").strip()
            try:
                shares = float(shares_text) if shares_text else None
                avg_cost = float(cost_text) if cost_text else 0.0
            except ValueError:
                shares = None

            if shares is None:
                problem_rows.append(symbol)
                continue
            result.append({"symbol": symbol, "shares": shares, "avg_cost": avg_cost})

        if problem_rows:
            QMessageBox.warning(
                self,
                "A few Shares cells need fixing",
                "I couldn't read the number of shares for: " + ", ".join(problem_rows) + ".\n\n"
                "Double-click those Shares cells to fill them in (or select and remove "
                "the row if you don't want to import that stock), then press Import again.",
            )
            return

        if not result:
            QMessageBox.information(self, "Nothing to import", "The table is empty.")
            return

        self._holdings = result
        self.accept()

    def holdings(self) -> list[dict]:
        return self._holdings
