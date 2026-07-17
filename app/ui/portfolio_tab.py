import logging
from datetime import date
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.storage import load_state, save_state
from app.ui import theme
from app.ui.import_dialog import ImportReviewDialog
from app.ui.suggest_dialog import SuggestDialog

log = logging.getLogger(__name__)

HOLDING_COLUMNS = ["Symbol", "Shares", "Avg Cost ($)"]
WATCH_COLUMNS = ["Symbol", "Added Price", "Current Price", "Since Added", "Today", "Added On"]
# Column indexes, named for readability where the table is touched below.
WATCH_COL_SYMBOL, WATCH_COL_ADDED_PRICE, WATCH_COL_CURRENT, WATCH_COL_SINCE_ADDED, WATCH_COL_INTRADAY, WATCH_COL_ADDED_ON = range(6)


class WatchlistPriceThread(QThread):
    """One-shot background fetch of current price + intraday change for a
    batch of watchlist symbols, so looking them up never blocks the UI."""

    price_ready = Signal(str, float, object)  # symbol, price, intraday_change_pct (may be None)

    def __init__(self, symbols, parent=None):
        super().__init__(parent)
        self._symbols = list(symbols)

    def run(self):
        from app.chart_data import DEFAULT_TIMEFRAME, fetch_bars

        for symbol in self._symbols:
            bars = fetch_bars(symbol, DEFAULT_TIMEFRAME)
            if bars is not None and bars.price is not None:
                self.price_ready.emit(symbol, float(bars.price), bars.change_pct)


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(theme.hint_label_style())
    label.setWordWrap(True)
    return label


def _fmt_price(price) -> str:
    return f"${price:,.2f}" if price is not None else "—"


def _pct_cell(pct) -> QTableWidgetItem:
    if pct is None:
        item = QTableWidgetItem("—")
        item.setForeground(QColor(theme.MUTED))
        return item
    item = QTableWidgetItem(f"{pct:+.2f}%")
    item.setForeground(QColor(theme.BUY if pct >= 0 else theme.SELL))
    return item


class PortfolioTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._watch_price_thread = None
        # True while reload_from_state() is repopulating the tables, so the
        # itemChanged signals it fires don't each schedule a pointless autosave.
        self._loading = False
        # Debounce: coalesce a burst of edits (typing in a cell, cash spinbox
        # clicks) into one disk write after a short quiet period.
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(800)
        self._save_timer.timeout.connect(self._autosave)
        self._build_ui()
        self.reload_from_state()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(12)

        layout.addWidget(
            _hint(
                "Tell the bot what you own and how much cash you can invest. "
                "It uses this to decide which buy and sell suggestions to send you."
            )
        )

        # --- Cash card ---
        cash_box = QGroupBox("$  Cash ready to invest")
        cash_layout = QHBoxLayout(cash_box)
        self.cash_input = QDoubleSpinBox()
        self.cash_input.setRange(0, 1_000_000_000)
        self.cash_input.setDecimals(2)
        self.cash_input.setPrefix("$ ")
        self.cash_input.setMinimumWidth(180)
        self.cash_input.setToolTip("Money sitting in your brokerage account that you could use to buy stocks.")
        self.cash_input.valueChanged.connect(self._schedule_save)
        cash_layout.addWidget(self.cash_input)
        cash_layout.addWidget(_hint("Money you could spend on new stock purchases."))
        cash_layout.addStretch()
        layout.addWidget(cash_box)

        # --- Holdings card ---
        holdings_box = QGroupBox("▣  Stocks you own")
        holdings_layout = QVBoxLayout(holdings_box)
        holdings_layout.addWidget(
            _hint("Double-click a cell to edit. \"Avg Cost\" is roughly what you paid per share.")
        )
        self.holdings_table = QTableWidget(0, len(HOLDING_COLUMNS))
        self.holdings_table.setHorizontalHeaderLabels(HOLDING_COLUMNS)
        self.holdings_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.holdings_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.holdings_table.setAlternatingRowColors(True)
        self.holdings_table.verticalHeader().setVisible(False)
        # Tall enough for the app's styled QLineEdit (7px vertical padding) to
        # render its inline cell editor without clipping the text being typed.
        self.holdings_table.verticalHeader().setDefaultSectionSize(40)
        self.holdings_table.itemChanged.connect(self._schedule_save)
        holdings_layout.addWidget(self.holdings_table)

        holdings_buttons = QHBoxLayout()
        add_holding_btn = QPushButton("＋ Add Stock")
        add_holding_btn.clicked.connect(self._add_holding_row)
        import_btn = QPushButton("Import from Screenshot")
        import_btn.setToolTip(
            "Take a screenshot of your holdings in your brokerage app or website,\n"
            "and I'll read the stocks, share counts, and costs out of it for you."
        )
        import_btn.clicked.connect(self._import_from_screenshot)
        remove_holding_btn = QPushButton("Remove Selected")
        remove_holding_btn.setProperty("danger", True)
        remove_holding_btn.clicked.connect(self._remove_selected_holding)
        holdings_buttons.addWidget(add_holding_btn)
        holdings_buttons.addWidget(import_btn)
        holdings_buttons.addWidget(remove_holding_btn)
        holdings_buttons.addStretch()
        holdings_layout.addLayout(holdings_buttons)
        layout.addWidget(holdings_box, stretch=3)

        # --- Watchlist card ---
        watch_box = QGroupBox("◇  Stocks you're watching")
        watch_layout = QVBoxLayout(watch_box)
        watch_layout.addWidget(
            _hint("Stocks you don't own yet — the bot will tell you when it might be a good time to buy in.")
        )
        self.watchlist_table = QTableWidget(0, len(WATCH_COLUMNS))
        self.watchlist_table.setHorizontalHeaderLabels(WATCH_COLUMNS)
        self.watchlist_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.watchlist_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.watchlist_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.watchlist_table.setAlternatingRowColors(True)
        self.watchlist_table.verticalHeader().setVisible(False)
        watch_layout.addWidget(self.watchlist_table)

        add_watch_row = QHBoxLayout()
        self.watchlist_input = QLineEdit()
        self.watchlist_input.setPlaceholderText("Type a ticker symbol, e.g. NVDA, and press Enter")
        self.watchlist_input.returnPressed.connect(self._add_watchlist_symbol)
        add_watch_row.addWidget(self.watchlist_input)
        add_watch_btn = QPushButton("＋ Watch")
        add_watch_btn.clicked.connect(self._add_watchlist_symbol)
        add_watch_row.addWidget(add_watch_btn)
        suggest_btn = QPushButton("Suggest Stocks")
        suggest_btn.setToolTip(
            "Not sure what to watch? I'll look at what's moving in the market right now\n"
            "(big gainers, heavily traded, possibly undervalued) and let you pick."
        )
        suggest_btn.clicked.connect(self._suggest_stocks)
        add_watch_row.addWidget(suggest_btn)
        remove_watch_btn = QPushButton("Remove Selected")
        remove_watch_btn.setProperty("danger", True)
        remove_watch_btn.clicked.connect(self._remove_selected_watchlist)
        add_watch_row.addWidget(remove_watch_btn)
        watch_layout.addLayout(add_watch_row)
        layout.addWidget(watch_box, stretch=2)

        # --- Intel paper portfolio (M16, READ-ONLY: the platform's own
        # suggestion track record — separate store, never your holdings) ---
        paper_box = QGroupBox("🧠  Intel paper portfolio (read-only)")
        paper_layout = QVBoxLayout(paper_box)
        paper_layout.addWidget(_hint(
            "The intel engine's paper track record — its own simulated book, "
            "kept separate from your real holdings above."))
        self.paper_summary = QLabel("No paper track record yet.")
        self.paper_summary.setWordWrap(True)
        paper_layout.addWidget(self.paper_summary)
        layout.addWidget(paper_box)
        self._refresh_paper_summary()

        # --- Autosave status ---
        save_row = QHBoxLayout()
        save_row.addStretch()
        self.save_status = QLabel("Changes save automatically")
        self.save_status.setStyleSheet(theme.hint_label_style())
        save_row.addWidget(self.save_status)
        layout.addLayout(save_row)

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _refresh_paper_summary(self):
        """Read-only view of the intel paper book; absent store = quiet."""
        try:
            from app.intel.decision.portfolio import PaperPortfolioStore
            from app.storage import APP_SUPPORT_DIR
            store = PaperPortfolioStore(APP_SUPPORT_DIR / "intel")
            if not store.path.exists():
                self.paper_summary.setText(
                    "No paper track record yet — it accrues once intel "
                    "sweeps start proposing.")
                return
            state = store.load()
            positions = state.get("positions", {})
            history = state.get("equity_history", [])
            equity = history[-1]["equity"] if history else state.get("cash", 0)
            lines = [f"Equity ${equity:,.0f} · cash ${state.get('cash', 0):,.0f}"
                     f" · {len(positions)} open position"
                     f"{'s' if len(positions) != 1 else ''}"]
            for symbol, pos in sorted(positions.items()):
                lines.append(f"  {symbol}: {pos['shares']:g} sh @ "
                             f"${pos['entry_price']:,.2f} "
                             f"(since {pos.get('entry_date', '?')})")
            self.paper_summary.setText("\n".join(lines))
        except Exception:  # noqa: BLE001 — a bad paper store never breaks the tab
            log.exception("paper summary failed")
            self.paper_summary.setText("Paper portfolio unavailable.")

    def reload_from_state(self):
        self._loading = True
        try:
            state = load_state()
            self.cash_input.setValue(state.get("cash_available", 0.0))

            self.holdings_table.setRowCount(0)
            for holding in state.get("holdings", []):
                self._add_holding_row(
                    symbol=holding["symbol"],
                    shares=holding["shares"],
                    avg_cost=holding["avg_cost"],
                )

            self.watchlist_table.setRowCount(0)
            for entry in state.get("watchlist", []):
                # Backfill: older saves stored watchlist as a plain list of symbol strings.
                if isinstance(entry, str):
                    entry = {"symbol": entry, "added_price": None, "added_at": None}
                self._add_watchlist_row(
                    entry["symbol"],
                    entry.get("added_price"),
                    entry.get("added_at"),
                )
        finally:
            self._loading = False
        self._refresh_watchlist_prices()

    def _add_holding_row(self, symbol="", shares=0.0, avg_cost=0.0):
        row = self.holdings_table.rowCount()
        self.holdings_table.insertRow(row)
        self.holdings_table.setItem(row, 0, QTableWidgetItem(str(symbol).upper()))
        self.holdings_table.setItem(row, 1, QTableWidgetItem(str(shares)))
        self.holdings_table.setItem(row, 2, QTableWidgetItem(str(avg_cost)))

    def _import_from_screenshot(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a screenshot of your portfolio",
            str(Path.home() / "Desktop"),
            "Images (*.png *.jpg *.jpeg *.heic *.tiff *.bmp)",
        )
        if not path:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from app.ocr import ocr_image
            from app.portfolio_parser import extract_holdings

            observations = ocr_image(path)
            holdings = extract_holdings(observations)
        except Exception as exc:  # noqa: BLE001 - surface any OCR failure to the user
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(
                self,
                "Couldn't read that image",
                f"Something went wrong while reading the screenshot:\n{exc}",
            )
            return
        QApplication.restoreOverrideCursor()

        if not holdings:
            QMessageBox.information(
                self,
                "No stocks found",
                "I couldn't find any stock holdings in that screenshot.\n\n"
                "Tips: crop to just the holdings table, make sure ticker symbols "
                "(like AAPL) and share counts are visible, and avoid blurry images.",
            )
            return

        dialog = ImportReviewDialog(holdings, self)
        if dialog.exec() != QDialog.Accepted:
            return

        imported = dialog.holdings()
        if not imported:
            return

        # Merge: update rows for symbols already in the table, add the rest.
        existing = {}
        for row in range(self.holdings_table.rowCount()):
            item = self.holdings_table.item(row, 0)
            if item:
                existing[item.text().strip().upper()] = row

        for holding in imported:
            if holding["symbol"] in existing:
                row = existing[holding["symbol"]]
                self.holdings_table.setItem(row, 1, QTableWidgetItem(f"{holding['shares']:g}"))
                self.holdings_table.setItem(row, 2, QTableWidgetItem(f"{holding['avg_cost']:g}"))
            else:
                self._add_holding_row(holding["symbol"], holding["shares"], holding["avg_cost"])

        QMessageBox.information(
            self,
            "Imported",
            f"Added {len(imported)} stock(s) from your screenshot.\n"
            "Look them over — changes are saved automatically.",
        )

    def _remove_selected_holding(self):
        rows = sorted({idx.row() for idx in self.holdings_table.selectedIndexes()}, reverse=True)
        if not rows:
            QMessageBox.information(self, "Nothing selected", "Click a row in the table first, then press Remove.")
            return
        for row in rows:
            self.holdings_table.removeRow(row)
        self._schedule_save()

    def _watchlist_symbols(self):
        symbols = []
        for row in range(self.watchlist_table.rowCount()):
            item = self.watchlist_table.item(row, WATCH_COL_SYMBOL)
            if item:
                symbols.append(item.text())
        return symbols

    def is_watching(self, symbol: str) -> bool:
        return str(symbol).strip().upper() in self._watchlist_symbols()

    def add_watch_symbol(self, symbol, price=None, intraday_pct=None) -> bool:
        """Add a symbol to the watchlist from outside this tab (e.g. the Search
        tab). Persists via autosave. Returns False if already watched."""
        symbol = str(symbol).strip().upper()
        if not symbol or symbol in self._watchlist_symbols():
            return False
        added_at = date.today().isoformat()
        self._add_watchlist_row(symbol, price, added_at, price, intraday_pct)
        self._schedule_save()
        if price is None:
            # Caller had no price on hand; fill the row in the background.
            self._refresh_watchlist_prices()
        return True

    def _add_watchlist_row(self, symbol, added_price=None, added_at=None, current_price=None, intraday_pct=None):
        row = self.watchlist_table.rowCount()
        self.watchlist_table.insertRow(row)
        symbol = str(symbol).upper()

        symbol_item = QTableWidgetItem(symbol)
        symbol_item.setData(Qt.UserRole, {"added_price": added_price, "added_at": added_at})
        self.watchlist_table.setItem(row, WATCH_COL_SYMBOL, symbol_item)
        self.watchlist_table.setItem(row, WATCH_COL_ADDED_PRICE, QTableWidgetItem(_fmt_price(added_price)))
        self.watchlist_table.setItem(row, WATCH_COL_ADDED_ON, QTableWidgetItem(added_at or "—"))
        self._set_watchlist_price_cells(row, added_price, current_price, intraday_pct)

    def _set_watchlist_price_cells(self, row, added_price, current_price, intraday_pct):
        self.watchlist_table.setItem(row, WATCH_COL_CURRENT, QTableWidgetItem(_fmt_price(current_price)))

        since_added_pct = None
        if added_price and current_price is not None:
            since_added_pct = (current_price - added_price) / added_price * 100.0
        self.watchlist_table.setItem(row, WATCH_COL_SINCE_ADDED, _pct_cell(since_added_pct))
        self.watchlist_table.setItem(row, WATCH_COL_INTRADAY, _pct_cell(intraday_pct))

    def _add_watchlist_symbol(self):
        symbol = self.watchlist_input.text().strip().upper()
        if not symbol:
            return
        if symbol in self._watchlist_symbols():
            self.watchlist_input.clear()
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from app.chart_data import DEFAULT_TIMEFRAME, fetch_bars

            bars = fetch_bars(symbol, DEFAULT_TIMEFRAME)
        except Exception:  # noqa: BLE001 - network errors surface to the user below
            bars = None
        QApplication.restoreOverrideCursor()

        if bars is None or bars.price is None:
            QMessageBox.warning(
                self,
                "Couldn't fetch price",
                f"Couldn't look up a current price for {symbol}. Check the symbol and try again.",
            )
            return

        added_at = date.today().isoformat()
        self._add_watchlist_row(symbol, bars.price, added_at, bars.price, bars.change_pct)
        self.watchlist_input.clear()
        self._schedule_save()

    def _refresh_watchlist_prices(self):
        symbols = self._watchlist_symbols()
        if not symbols:
            return
        if self._watch_price_thread is not None and self._watch_price_thread.isRunning():
            self._watch_price_thread.wait(2000)
        self._watch_price_thread = WatchlistPriceThread(symbols, self)
        self._watch_price_thread.price_ready.connect(self._on_watchlist_price)
        self._watch_price_thread.start()

    def _on_watchlist_price(self, symbol, price, intraday_pct):
        for row in range(self.watchlist_table.rowCount()):
            item = self.watchlist_table.item(row, WATCH_COL_SYMBOL)
            if item and item.text() == symbol:
                added_price = (item.data(Qt.UserRole) or {}).get("added_price")
                self._set_watchlist_price_cells(row, added_price, price, intraday_pct)
                break

    def shutdown(self):
        # Flush a queued edit that the debounce timer hasn't written yet.
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._persist()
        if self._watch_price_thread is not None and self._watch_price_thread.isRunning():
            self._watch_price_thread.wait(2000)

    def _suggest_stocks(self):
        # Don't suggest anything the user already owns or watches.
        exclude = set()
        for row in range(self.holdings_table.rowCount()):
            item = self.holdings_table.item(row, 0)
            if item:
                exclude.add(item.text().strip().upper())
        exclude.update(self._watchlist_symbols())

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from app.suggestions import fetch_suggestions

            suggestions = fetch_suggestions(exclude)
        except Exception as exc:  # noqa: BLE001 - network errors go to the user
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Couldn't fetch suggestions", str(exc))
            return
        QApplication.restoreOverrideCursor()

        if not suggestions:
            QMessageBox.information(
                self,
                "Nothing new to suggest",
                "The market movers right now are all already in your portfolio or watchlist. "
                "Try again later!",
            )
            return

        dialog = SuggestDialog(suggestions, self)
        if dialog.exec() != QDialog.Accepted:
            return

        symbols = dialog.selected_symbols()
        if not symbols:
            return
        price_by_symbol = {s["symbol"]: s.get("price") for s in suggestions}
        added_at = date.today().isoformat()
        for symbol in symbols:
            price = price_by_symbol.get(symbol)
            self._add_watchlist_row(symbol, price, added_at, price)
        self._schedule_save()
        self._refresh_watchlist_prices()
        QMessageBox.information(
            self,
            "Added to watchlist",
            f"Added {len(symbols)} stock(s) to your watchlist.\n"
            "They're saved automatically — the bot will start "
            "sending you signals for them on the next check.",
        )

    def _remove_selected_watchlist(self):
        rows = sorted({idx.row() for idx in self.watchlist_table.selectedIndexes()}, reverse=True)
        if not rows:
            QMessageBox.information(self, "Nothing selected", "Click a row in the table first, then press Remove.")
            return
        for row in rows:
            self.watchlist_table.removeRow(row)
        self._schedule_save()

    def _schedule_save(self, *args):
        """Queue an autosave. Coalesces rapid edits via the debounce timer; a
        no-op while reload_from_state() is repopulating the tables."""
        if self._loading:
            return
        self.save_status.setText("Saving…")
        self._save_timer.start()

    def _autosave(self):
        self._persist()
        self.save_status.setText("✓ All changes saved")

    def _persist(self):
        """Write the current tables to disk. Unlike a manual save, this runs on
        every edit, so an unparseable in-progress cell (e.g. a half-typed
        number) is skipped silently rather than interrupting with a dialog —
        it gets saved once the value is valid and the next edit fires."""
        state = load_state()
        state["cash_available"] = self.cash_input.value()

        holdings = []
        for row in range(self.holdings_table.rowCount()):
            symbol_item = self.holdings_table.item(row, 0)
            shares_item = self.holdings_table.item(row, 1)
            cost_item = self.holdings_table.item(row, 2)
            symbol = (symbol_item.text() if symbol_item else "").strip().upper()
            if not symbol:
                continue
            try:
                shares = float(shares_item.text()) if shares_item else 0.0
                avg_cost = float(cost_item.text()) if cost_item else 0.0
            except ValueError:
                continue
            holdings.append({"symbol": symbol, "shares": shares, "avg_cost": avg_cost})
        state["holdings"] = holdings

        watchlist = []
        for row in range(self.watchlist_table.rowCount()):
            symbol_item = self.watchlist_table.item(row, WATCH_COL_SYMBOL)
            if not symbol_item:
                continue
            meta = symbol_item.data(Qt.UserRole) or {}
            watchlist.append(
                {
                    "symbol": symbol_item.text(),
                    "added_price": meta.get("added_price"),
                    "added_at": meta.get("added_at"),
                }
            )
        state["watchlist"] = watchlist

        save_state(state)
