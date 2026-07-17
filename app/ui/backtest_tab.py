"""Backtest tab: strategy research on top of the app's live signal engines.

Six views inside one tab:

  Setup      – every backtest input, pre-filled from the Settings page
  Results    – performance dashboard, equity/drawdown charts, exports
  Trades     – every simulated trade with full signal attribution
  Replay     – step through history one trading day at a time
  Optimize   – parameter grid search + walk-forward + heatmaps
  Strategies – save / load / duplicate / favorite / compare configurations

Heavy work (data fetch, simulation, grids) runs on QThread workers with
progress, ETA, pause and cancel — the UI never blocks.
"""

import csv
import datetime
import json
import threading

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.backtest import optimizer as bt_optimizer
from app.backtest import runner as bt_runner
from app.backtest import store as bt_store
from app.backtest.config import (
    COMBINE_ALL,
    COMBINE_ANY,
    COMBINE_WEIGHTED,
    EXEC_CLOSE,
    EXEC_NEXT_OPEN,
    INTEL,
    NEWS,
    BacktestConfig,
    config_from_settings,
)
from app.backtest.engine import CancelledError
from app.backtest.metrics import regime_breakdown
from app.storage import load_state
from app.strategies import ANALYST, MOVING_AVERAGE, RSI
from app.ui import theme
from app.ui.backtest_charts import DrawdownCanvas, EquityCanvas, HeatmapCanvas

_STRATEGY_ROWS = [
    (MOVING_AVERAGE, "Moving Average crossover"),
    (RSI, "RSI oversold / overbought"),
    (NEWS, "News signals (rule-based replay)"),
    (ANALYST, "Analyst price targets"),
    (INTEL, "Intel score threshold (PIT history)"),
]


# =============================================================================
# Background workers
# =============================================================================
class BacktestWorker(QThread):
    progress = Signal(int, int)          # done, total (simulation days)
    status = Signal(str)
    finished_ok = Signal(object, object)  # (BacktestResult, monte_carlo dict|None)
    failed = Signal(str)

    def __init__(self, cfg: BacktestConfig, api_key: str, parent=None):
        super().__init__(parent)
        self._cfg = cfg
        self._api_key = api_key
        self._stop = threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            result = bt_runner.run(
                self._cfg, self._api_key,
                progress=lambda d, t: self.progress.emit(d, t),
                should_stop=self._stop.is_set,
                status=lambda s: self.status.emit(s),
            )
            mc = bt_optimizer.monte_carlo(result.trades, self._cfg)
            self.finished_ok.emit(result, mc)
        except CancelledError:
            self.failed.emit("Backtest cancelled.")
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            self.failed.emit(str(exc))


class OptimizeWorker(QThread):
    progress = Signal(int, int, float)   # done, total, eta seconds
    status = Signal(str)
    finished_ok = Signal(list)
    failed = Signal(str)

    def __init__(self, cfg, spec, api_key, walk_forward, parent=None):
        super().__init__(parent)
        self._cfg, self._spec = cfg, spec
        self._api_key = api_key
        self._walk_forward = walk_forward
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()

    def cancel(self):
        self._stop.set()
        self._resume.set()

    def set_paused(self, paused: bool):
        if paused:
            self._resume.clear()
        else:
            self._resume.set()

    def _should_stop(self):
        self._resume.wait()              # blocks the grid while paused
        return self._stop.is_set()

    def run(self):
        try:
            prepared = bt_runner.prepare_data(
                self._cfg, self._api_key, status=lambda s: self.status.emit(s)
            )
            rows = bt_optimizer.run_grid(
                self._cfg, self._spec, prepared,
                progress=lambda d, t, eta: self.progress.emit(d, t, eta),
                should_stop=self._should_stop,
                walk_forward=self._walk_forward,
            )
            self.finished_ok.emit(rows)
        except CancelledError:
            self.failed.emit("Optimization cancelled.")
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


# =============================================================================
# The tab
# =============================================================================
class BacktestTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None
        self._opt_worker = None
        self._result = None
        self._monte = None
        self._opt_rows = []
        self._build_ui()
        self._load_defaults_from_settings()

    # ------------------------------------------------------------------ UI --
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("⧗ Backtest")
        title.setStyleSheet(theme.title_label_style())
        header.addWidget(title)
        hint = QLabel("Would your current signal settings have made money? "
                      "Simulated day by day — no look-ahead.")
        hint.setStyleSheet(theme.hint_label_style())
        header.addWidget(hint)
        header.addStretch()
        root.addLayout(header)

        self.views = QTabWidget()
        self.views.setDocumentMode(True)
        self.views.addTab(self._build_setup(), "Setup")
        self.views.addTab(self._build_results(), "Results")
        self.views.addTab(self._build_trades(), "Trades")
        self.views.addTab(self._build_replay(), "Replay")
        self.views.addTab(self._build_optimize(), "Optimize")
        self.views.addTab(self._build_strategies(), "Strategies")
        root.addWidget(self.views, stretch=1)

    # --- Setup ---------------------------------------------------------------
    def _build_setup(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        form_host = QWidget()
        grid = QGridLayout(form_host)
        grid.setSpacing(10)

        # Universe & period
        g_universe = QGroupBox("Universe && period")
        f = QFormLayout(g_universe)
        self.symbols_edit = QLineEdit()
        self.symbols_edit.setPlaceholderText("AAPL, NVDA, PLTR …")
        watch_btn = QPushButton("Use watchlist + holdings")
        watch_btn.clicked.connect(self._fill_watchlist)
        sym_row = QHBoxLayout()
        sym_row.addWidget(self.symbols_edit, stretch=1)
        sym_row.addWidget(watch_btn)
        f.addRow("Tickers", sym_row)
        self.years_combo = QComboBox()
        for label, years in (("1 year", 1), ("3 years", 3), ("5 years", 5),
                             ("10 years", 10), ("Max available", 0)):
            self.years_combo.addItem(label, years)
        self.years_combo.setCurrentIndex(1)
        f.addRow("History", self.years_combo)
        self.benchmark_combo = QComboBox()
        self.benchmark_combo.setEditable(True)
        self.benchmark_combo.addItems(["SPY", "QQQ", "DIA", "IWM"])
        f.addRow("Benchmark", self.benchmark_combo)

        # Capital & execution
        g_capital = QGroupBox("Capital && execution")
        f2 = QFormLayout(g_capital)
        self.capital_spin = _dspin(100, 10_000_000, 10_000, prefix="$", decimals=0)
        f2.addRow("Starting capital", self.capital_spin)
        self.sizing_combo = QComboBox()
        self.sizing_combo.addItem("100% of portfolio", "all")
        self.sizing_combo.addItem("Fixed dollar amount", "dollar")
        self.sizing_combo.addItem("Fixed % of portfolio", "pct")
        self.sizing_combo.setCurrentIndex(2)
        self.sizing_value = _dspin(1, 1_000_000, 25, decimals=0)
        srow = QHBoxLayout()
        srow.addWidget(self.sizing_combo, stretch=1)
        srow.addWidget(self.sizing_value)
        f2.addRow("Position size", srow)
        self.max_positions = _spin(1, 50, 4)
        f2.addRow("Max open positions", self.max_positions)
        self.commission = _dspin(0, 100, 0, prefix="$", decimals=2)
        f2.addRow("Commission / side", self.commission)
        self.slippage = _dspin(0, 5, 0.05, suffix=" %", decimals=2)
        f2.addRow("Slippage", self.slippage)
        self.buy_exec = _exec_combo()
        f2.addRow("Buy execution", self.buy_exec)
        self.sell_exec = _exec_combo()
        f2.addRow("Sell execution", self.sell_exec)

        # Buy rules
        g_buy = QGroupBox("Buy rules")
        f3 = QFormLayout(g_buy)
        self.buy_checks = {}
        for key, label in _STRATEGY_ROWS:
            cb = QCheckBox(label)
            self.buy_checks[key] = cb
            f3.addRow(cb)
        self.buy_checks[MOVING_AVERAGE].setChecked(True)
        self.buy_checks[RSI].setChecked(True)
        self.analyst_note = QLabel("Historical analyst targets unavailable — "
                                   "this strategy is skipped in backtests.")
        self.analyst_note.setStyleSheet(theme.hint_label_style())
        self.analyst_note.setWordWrap(True)
        f3.addRow(self.analyst_note)
        self.combine_combo = QComboBox()
        self.combine_combo.addItem("Any enabled signal (OR)", COMBINE_ANY)
        self.combine_combo.addItem("All enabled signals (AND)", COMBINE_ALL)
        self.combine_combo.addItem("Weighted score", COMBINE_WEIGHTED)
        f3.addRow("Combine", self.combine_combo)
        self.min_score = _dspin(0.5, 10, 1, decimals=1)
        f3.addRow("Min weighted score", self.min_score)

        # Sell rules
        g_sell = QGroupBox("Sell rules")
        f4 = QFormLayout(g_sell)
        self.sell_checks = {}
        for key, label in _STRATEGY_ROWS:
            cb = QCheckBox(label.replace("oversold / overbought", "overbought")
                           .replace("crossover", "cross downward"))
            self.sell_checks[key] = cb
            f4.addRow(cb)
        self.sell_checks[MOVING_AVERAGE].setChecked(True)
        self.sell_checks[RSI].setChecked(True)
        self.sell_combine_combo = QComboBox()
        self.sell_combine_combo.addItem("Any enabled signal (OR)", COMBINE_ANY)
        self.sell_combine_combo.addItem("All enabled signals (AND)", COMBINE_ALL)
        f4.addRow("Combine", self.sell_combine_combo)
        self.stop_loss = _dspin(0, 90, 0, suffix=" %", decimals=1)
        f4.addRow("Stop loss (0 = off)", self.stop_loss)
        self.take_profit = _dspin(0, 500, 0, suffix=" %", decimals=1)
        f4.addRow("Take profit (0 = off)", self.take_profit)
        self.trailing_stop = _dspin(0, 90, 0, suffix=" %", decimals=1)
        f4.addRow("Trailing stop (0 = off)", self.trailing_stop)
        self.max_hold = _spin(0, 1000, 0)
        f4.addRow("Max holding days (0 = off)", self.max_hold)
        self.cooldown = _spin(0, 250, 0)
        f4.addRow("Re-entry cooldown days", self.cooldown)

        # Strategy parameters
        g_params = QGroupBox("Strategy parameters (defaults from Settings)")
        f5 = QFormLayout(g_params)
        self.ma_short = _spin(2, 200, 20)
        self.ma_long = _spin(3, 400, 50)
        marow = QHBoxLayout()
        marow.addWidget(self.ma_short)
        marow.addWidget(QLabel("/"))
        marow.addWidget(self.ma_long)
        f5.addRow("MA short / long", marow)
        self.rsi_window = _spin(2, 100, 14)
        f5.addRow("RSI lookback", self.rsi_window)
        self.rsi_oversold = _dspin(1, 60, 30, decimals=0)
        self.rsi_overbought = _dspin(40, 99, 70, decimals=0)
        rrow = QHBoxLayout()
        rrow.addWidget(self.rsi_oversold)
        rrow.addWidget(QLabel("/"))
        rrow.addWidget(self.rsi_overbought)
        f5.addRow("RSI oversold / overbought", rrow)
        self.news_importance = _spin(0, 100, 70)
        self.news_confidence = _spin(0, 100, 75)
        nrow = QHBoxLayout()
        nrow.addWidget(self.news_importance)
        nrow.addWidget(QLabel("/"))
        nrow.addWidget(self.news_confidence)
        f5.addRow("News min importance / confidence", nrow)
        reset_btn = QPushButton("Reset to current Settings")
        reset_btn.clicked.connect(self._load_defaults_from_settings)
        f5.addRow(reset_btn)

        grid.addWidget(g_universe, 0, 0)
        grid.addWidget(g_capital, 0, 1)
        grid.addWidget(g_buy, 1, 0)
        grid.addWidget(g_sell, 1, 1)
        grid.addWidget(g_params, 2, 0, 1, 2)
        scroll.setWidget(form_host)
        outer.addWidget(scroll, stretch=1)

        # Run row
        run_row = QHBoxLayout()
        self.run_btn = QPushButton("▶  Run Backtest")
        self.run_btn.setProperty("primary", True)
        self.run_btn.clicked.connect(self._run_clicked)
        run_row.addWidget(self.run_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_clicked)
        run_row.addWidget(self.cancel_btn)
        self.progress = QProgressBar()
        self.progress.setStyleSheet(_progress_style())
        self.progress.setTextVisible(False)
        run_row.addWidget(self.progress, stretch=1)
        self.run_status = QLabel("Ready.")
        self.run_status.setStyleSheet(theme.hint_label_style())
        run_row.addWidget(self.run_status)
        outer.addLayout(run_row)
        return page

    # --- Results ---------------------------------------------------------------
    def _build_results(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self.warnings_label = QLabel("")
        self.warnings_label.setWordWrap(True)
        self.warnings_label.setStyleSheet(
            "color: #eab308; background: rgba(234,179,8,0.08); border-radius: 6px; padding: 6px;"
        )
        self.warnings_label.hide()
        layout.addWidget(self.warnings_label)

        self.stats_grid = QGridLayout()
        self.stats_grid.setHorizontalSpacing(18)
        self.stats_grid.setVerticalSpacing(4)
        stats_host = QWidget()
        stats_host.setLayout(self.stats_grid)
        layout.addWidget(stats_host)

        self.equity_chart = EquityCanvas()
        layout.addWidget(self.equity_chart, stretch=3)
        self.dd_chart = DrawdownCanvas()
        layout.addWidget(self.dd_chart, stretch=1)

        bottom = QHBoxLayout()
        self.extras_label = QLabel("")
        self.extras_label.setWordWrap(True)
        self.extras_label.setStyleSheet(theme.hint_label_style())
        bottom.addWidget(self.extras_label, stretch=1)
        for text, fn in (("Export trades CSV", self._export_csv),
                         ("Export strategy JSON", self._export_json),
                         ("Export report", self._export_report),
                         ("Export chart PNG", self._export_png)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bottom.addWidget(b)
        layout.addLayout(bottom)
        return page

    # --- Trades ------------------------------------------------------------------
    def _build_trades(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        hint = QLabel("Every simulated trade, with the exact signals that caused it. "
                      "Click a row to highlight it on the equity curve.")
        hint.setStyleSheet(theme.hint_label_style())
        layout.addWidget(hint)
        cols = ["#", "Ticker", "Buy date", "Buy $", "Sell date", "Sell $",
                "Return %", "P&L $", "Days", "Buy reasons", "Sell reasons", "News"]
        self.trades_table = QTableWidget(0, len(cols))
        self.trades_table.setHorizontalHeaderLabels(cols)
        hh = self.trades_table.horizontalHeader()
        for c in range(len(cols)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(9, QHeaderView.Stretch)
        hh.setSectionResizeMode(10, QHeaderView.Stretch)
        self.trades_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.trades_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.trades_table.setAlternatingRowColors(True)
        self.trades_table.verticalHeader().setVisible(False)
        self.trades_table.setSortingEnabled(True)
        self.trades_table.itemSelectionChanged.connect(self._trade_row_selected)
        layout.addWidget(self.trades_table, stretch=1)
        return page

    # --- Replay ------------------------------------------------------------------
    def _build_replay(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        hint = QLabel("Step through the backtest day by day — exactly what the "
                      "algorithm saw and did at each close.")
        hint.setStyleSheet(theme.hint_label_style())
        layout.addWidget(hint)

        controls = QHBoxLayout()
        self.replay_prev = QPushButton("◀")
        self.replay_prev.setFixedWidth(44)
        self.replay_prev.clicked.connect(lambda: self._step_replay(-1))
        controls.addWidget(self.replay_prev)
        self.replay_slider = QSlider(Qt.Horizontal)
        self.replay_slider.valueChanged.connect(self._show_replay_frame)
        controls.addWidget(self.replay_slider, stretch=1)
        self.replay_next = QPushButton("▶")
        self.replay_next.setFixedWidth(44)
        self.replay_next.clicked.connect(lambda: self._step_replay(1))
        controls.addWidget(self.replay_next)
        layout.addLayout(controls)

        self.replay_header = QLabel("Run a backtest first.")
        self.replay_header.setStyleSheet("font-size: 14px; font-weight: 700;")
        layout.addWidget(self.replay_header)
        self.replay_actions = QLabel("")
        self.replay_actions.setStyleSheet(f"color: {theme.GREEN};")
        layout.addWidget(self.replay_actions)

        cols = ["Ticker", "Close", "MA short", "MA long", "RSI",
                "Buy vote", "Sell vote", "Held", "News"]
        self.replay_table = QTableWidget(0, len(cols))
        self.replay_table.setHorizontalHeaderLabels(cols)
        hh = self.replay_table.horizontalHeader()
        for c in range(len(cols)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(8, QHeaderView.Stretch)
        self.replay_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.replay_table.verticalHeader().setVisible(False)
        self.replay_table.setAlternatingRowColors(True)
        layout.addWidget(self.replay_table, stretch=1)
        return page

    # --- Optimize ------------------------------------------------------------------
    def _build_optimize(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        spec_row = QHBoxLayout()
        g_spec = QGroupBox("Parameter grid (comma-separated; blank = keep current)")
        f = QFormLayout(g_spec)
        self.opt_ma = QLineEdit("5/20, 5/30, 10/50, 20/100, 50/200")
        f.addRow("MA pairs (short/long)", self.opt_ma)
        self.opt_rsi_w = QLineEdit("10, 14, 21")
        f.addRow("RSI lookbacks", self.opt_rsi_w)
        self.opt_rsi_lo = QLineEdit("20, 30, 40")
        f.addRow("RSI buy levels", self.opt_rsi_lo)
        self.opt_rsi_hi = QLineEdit("60, 70, 80")
        f.addRow("RSI sell levels", self.opt_rsi_hi)
        self.opt_news_imp = QLineEdit("")
        f.addRow("News importance", self.opt_news_imp)
        self.opt_news_conf = QLineEdit("")
        f.addRow("News confidence", self.opt_news_conf)
        self.walk_forward_check = QCheckBox(
            "Walk-forward validation (train on first 70%, verify on unseen 30%)"
        )
        self.walk_forward_check.setChecked(True)
        f.addRow(self.walk_forward_check)
        spec_row.addWidget(g_spec, stretch=1)
        layout.addLayout(spec_row)

        run_row = QHBoxLayout()
        self.opt_run_btn = QPushButton("▶  Run Optimization")
        self.opt_run_btn.setProperty("primary", True)
        self.opt_run_btn.clicked.connect(self._optimize_clicked)
        run_row.addWidget(self.opt_run_btn)
        self.opt_pause_btn = QPushButton("Pause")
        self.opt_pause_btn.setCheckable(True)
        self.opt_pause_btn.setEnabled(False)
        self.opt_pause_btn.toggled.connect(self._opt_pause_toggled)
        run_row.addWidget(self.opt_pause_btn)
        self.opt_cancel_btn = QPushButton("Cancel")
        self.opt_cancel_btn.setEnabled(False)
        self.opt_cancel_btn.clicked.connect(self._opt_cancel_clicked)
        run_row.addWidget(self.opt_cancel_btn)
        self.opt_progress = QProgressBar()
        self.opt_progress.setStyleSheet(_progress_style())
        self.opt_progress.setTextVisible(False)
        run_row.addWidget(self.opt_progress, stretch=1)
        self.opt_status = QLabel("Grid: —")
        self.opt_status.setStyleSheet(theme.hint_label_style())
        run_row.addWidget(self.opt_status)
        layout.addLayout(run_row)

        split = QHBoxLayout()
        cols = ["Parameters", "Return %", "Sharpe", "Max DD %", "Win %",
                "Trades", "vs Bench %", "OOS Return %", "Overfit?"]
        self.opt_table = QTableWidget(0, len(cols))
        self.opt_table.setHorizontalHeaderLabels(cols)
        hh = self.opt_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(cols)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.opt_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.opt_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.opt_table.setAlternatingRowColors(True)
        self.opt_table.verticalHeader().setVisible(False)
        self.opt_table.setSortingEnabled(True)
        self.opt_table.itemDoubleClicked.connect(self._apply_opt_row)
        split.addWidget(self.opt_table, stretch=3)

        right = QVBoxLayout()
        self.heatmap_metric = QComboBox()
        for label, key, hib in (("Return %", "return_pct", True),
                                ("Sharpe", "sharpe", True),
                                ("Win rate %", "win_rate_pct", True),
                                ("Max drawdown %", "max_dd_pct", False)):
            self.heatmap_metric.addItem(label, (key, hib))
        self.heatmap_metric.currentIndexChanged.connect(self._refresh_heatmap)
        right.addWidget(self.heatmap_metric)
        self.heatmap = HeatmapCanvas()
        right.addWidget(self.heatmap, stretch=1)
        apply_hint = QLabel("Double-click a row to load those parameters into Setup.")
        apply_hint.setStyleSheet(theme.hint_label_style())
        apply_hint.setWordWrap(True)
        right.addWidget(apply_hint)
        split.addLayout(right, stretch=2)
        layout.addLayout(split, stretch=1)
        return page

    # --- Strategies ------------------------------------------------------------------
    def _build_strategies(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        hint = QLabel("Saved strategies with their last results — a side-by-side "
                      "comparison of everything you've tried.")
        hint.setStyleSheet(theme.hint_label_style())
        layout.addWidget(hint)

        cols = ["★", "Name", "Parameters", "Return %", "Sharpe", "Max DD %",
                "Win %", "Trades", "Saved"]
        self.strategies_table = QTableWidget(0, len(cols))
        self.strategies_table.setHorizontalHeaderLabels(cols)
        hh = self.strategies_table.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.strategies_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.strategies_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.strategies_table.setAlternatingRowColors(True)
        self.strategies_table.verticalHeader().setVisible(False)
        layout.addWidget(self.strategies_table, stretch=1)

        row = QHBoxLayout()
        save_btn = QPushButton("Save current setup")
        save_btn.setProperty("primary", True)
        save_btn.clicked.connect(self._save_strategy)
        row.addWidget(save_btn)
        for text, fn in (("Load", self._load_strategy),
                         ("Duplicate", self._duplicate_strategy),
                         ("★ Favorite", self._favorite_strategy)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        del_btn = QPushButton("Delete")
        del_btn.setProperty("danger", True)
        del_btn.clicked.connect(self._delete_strategy)
        row.addWidget(del_btn)
        row.addStretch()
        layout.addLayout(row)
        self._refresh_strategies()
        return page

    # ================================================================ config --
    def _load_defaults_from_settings(self):
        cfg = config_from_settings(load_state())
        self._apply_config(cfg, params_only=False)

    def _fill_watchlist(self):
        cfg = config_from_settings(load_state())
        self.symbols_edit.setText(", ".join(cfg.symbols))

    def current_config(self) -> BacktestConfig:
        symbols = [s.strip().upper() for s in self.symbols_edit.text().replace(";", ",").split(",") if s.strip()]
        return BacktestConfig(
            symbols=symbols,
            benchmark=self.benchmark_combo.currentText().strip().upper(),
            years=float(self.years_combo.currentData()),
            starting_capital=self.capital_spin.value(),
            sizing_mode=self.sizing_combo.currentData(),
            sizing_value=self.sizing_value.value(),
            max_positions=self.max_positions.value(),
            commission=self.commission.value(),
            slippage_pct=self.slippage.value(),
            buy_execution=self.buy_exec.currentData(),
            sell_execution=self.sell_exec.currentData(),
            buy_strategies=[k for k, cb in self.buy_checks.items() if cb.isChecked()],
            combine_mode=self.combine_combo.currentData(),
            min_score=self.min_score.value(),
            sell_strategies=[k for k, cb in self.sell_checks.items() if cb.isChecked()],
            sell_combine_mode=self.sell_combine_combo.currentData(),
            stop_loss_pct=self.stop_loss.value(),
            take_profit_pct=self.take_profit.value(),
            trailing_stop_pct=self.trailing_stop.value(),
            max_holding_days=self.max_hold.value(),
            cooldown_days=self.cooldown.value(),
            ma_short_window=self.ma_short.value(),
            ma_long_window=self.ma_long.value(),
            rsi_window=self.rsi_window.value(),
            rsi_oversold=self.rsi_oversold.value(),
            rsi_overbought=self.rsi_overbought.value(),
            news_min_importance=self.news_importance.value(),
            news_min_confidence=self.news_confidence.value(),
        )

    def _apply_config(self, cfg: BacktestConfig, params_only=False):
        if not params_only:
            self.symbols_edit.setText(", ".join(cfg.symbols))
            self.benchmark_combo.setCurrentText(cfg.benchmark)
            for i in range(self.years_combo.count()):
                if self.years_combo.itemData(i) == cfg.years:
                    self.years_combo.setCurrentIndex(i)
            self.capital_spin.setValue(cfg.starting_capital)
            _set_data(self.sizing_combo, cfg.sizing_mode)
            self.sizing_value.setValue(cfg.sizing_value)
            self.max_positions.setValue(cfg.max_positions)
            self.commission.setValue(cfg.commission)
            self.slippage.setValue(cfg.slippage_pct)
            _set_data(self.buy_exec, cfg.buy_execution)
            _set_data(self.sell_exec, cfg.sell_execution)
            for k, cb in self.buy_checks.items():
                cb.setChecked(k in cfg.buy_strategies)
            _set_data(self.combine_combo, cfg.combine_mode)
            self.min_score.setValue(cfg.min_score)
            for k, cb in self.sell_checks.items():
                cb.setChecked(k in cfg.sell_strategies)
            _set_data(self.sell_combine_combo, cfg.sell_combine_mode)
            self.stop_loss.setValue(cfg.stop_loss_pct)
            self.take_profit.setValue(cfg.take_profit_pct)
            self.trailing_stop.setValue(cfg.trailing_stop_pct)
            self.max_hold.setValue(cfg.max_holding_days)
            self.cooldown.setValue(cfg.cooldown_days)
        self.ma_short.setValue(cfg.ma_short_window)
        self.ma_long.setValue(cfg.ma_long_window)
        self.rsi_window.setValue(cfg.rsi_window)
        self.rsi_oversold.setValue(cfg.rsi_oversold)
        self.rsi_overbought.setValue(cfg.rsi_overbought)
        self.news_importance.setValue(cfg.news_min_importance)
        self.news_confidence.setValue(cfg.news_min_confidence)

    # ================================================================ running --
    def _run_clicked(self):
        cfg = self.current_config()
        if not cfg.symbols:
            QMessageBox.warning(self, "Backtest", "Add at least one ticker.")
            return
        if not cfg.buy_strategies:
            QMessageBox.warning(self, "Backtest", "Enable at least one buy strategy.")
            return
        key = load_state().get("finnhub_api_key", "")
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setRange(0, 0)
        self.run_status.setText("Preparing data…")
        self._worker = BacktestWorker(cfg, key)
        self._worker.progress.connect(self._on_progress)
        self._worker.status.connect(self.run_status.setText)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _cancel_clicked(self):
        if self._worker is not None:
            self._worker.cancel()

    def _on_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def _on_failed(self, message):
        self._reset_run_ui()
        self.run_status.setText(message)

    def _reset_run_ui(self):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)

    def _on_finished(self, result, monte):
        self._reset_run_ui()
        self._result = result
        self._monte = monte
        m = result.metrics
        self.run_status.setText(
            f"Done · {m['total_trades']} trades · {m['total_return_pct']:+.1f}%"
        )
        self._populate_results()
        self._populate_trades()
        self._populate_replay()
        self.views.setCurrentIndex(1)

    # ================================================================ results --
    def _populate_results(self):
        result = self._result
        m = result.metrics
        if result.warnings:
            self.warnings_label.setText("⚠  " + "\n⚠  ".join(result.warnings))
            self.warnings_label.show()
        else:
            self.warnings_label.hide()

        _clear_layout(self.stats_grid)
        stats = [
            ("Final value", _money(m["final_value"]), m["total_return_pct"] >= 0),
            ("Total return", f"{m['total_return_pct']:+.2f}%", m["total_return_pct"] >= 0),
            ("CAGR", f"{m['cagr_pct']:+.2f}%", m["cagr_pct"] >= 0),
            ("Benchmark", _pct(m["benchmark_return_pct"]), None),
            ("Alpha (ann.)", _pct(m["alpha_pct"]), (m["alpha_pct"] or 0) >= 0),
            ("Max drawdown", f"{m['max_drawdown_pct']:.2f}%", False),
            ("Sharpe", _num(m["sharpe"]), (m["sharpe"] or 0) >= 1),
            ("Sortino", _num(m["sortino"]), None),
            ("Calmar", _num(m["calmar"]), None),
            ("Info ratio", _num(m["information_ratio"]), None),
            ("Volatility (ann.)", f"{m['volatility_pct']:.1f}%", None),
            ("Profit factor", _num(m["profit_factor"]), (m["profit_factor"] or 0) >= 1.5),
            ("Trades", str(m["total_trades"]), None),
            ("Win rate", f"{m['win_rate_pct']:.1f}%", m["win_rate_pct"] >= 50),
            ("Avg win / loss", f"{_money(m['avg_win'])} / {_money(m['avg_loss'])}", None),
            ("Largest gain / loss", f"{m['largest_gain_pct']:+.1f}% / {m['largest_loss_pct']:+.1f}%", None),
            ("Avg holding", f"{m['avg_holding_days']:.1f} d", None),
            ("Exposure", f"{m['exposure_pct']:.1f}%", None),
            ("Avg cash", f"{m['avg_cash_pct']:.1f}%", None),
            ("Longest DD", f"{m['longest_drawdown_days']} d"
             + (f" · recovered in {m['recovery_days']} d" if m["recovery_days"] else " · not recovered"),
             None),
        ]
        per_row = 5
        for i, (label, value, good) in enumerate(stats):
            cell = QVBoxLayout()
            lab = QLabel(label)
            lab.setStyleSheet(theme.hint_label_style() + " font-size: 10px;")
            val = QLabel(value)
            color = (theme.GREEN if good else theme.RED) if good is not None else theme.TEXT
            val.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {color};")
            cell.addWidget(lab)
            cell.addWidget(val)
            host = QWidget()
            host.setLayout(cell)
            self.stats_grid.addWidget(host, i // per_row, i % per_row)

        self.equity_chart.set_result(result.daily, result.trades)
        self.dd_chart.set_drawdown(m["drawdown_series"])

        extras = []
        regimes = regime_breakdown(result.daily)
        if regimes:
            extras.append("Regimes:  " + "  ·  ".join(
                f"{name} {r['annualized_pct']:+.1f}%/yr ({r['days']}d)"
                for name, r in regimes.items()))
        if self._monte:
            mc = self._monte
            extras.append(
                f"Monte Carlo ({mc['n_sims']} sims):  median {_money(mc['p50'])} · "
                f"90% band {_money(mc['p5'])} – {_money(mc['p95'])} · "
                f"P(loss) {mc['prob_loss_pct']:.0f}%")
        if result.per_symbol:
            ranked = sorted(result.per_symbol.items(), key=lambda kv: kv[1]["pnl"], reverse=True)
            best, worst = ranked[0], ranked[-1]
            extras.append(
                f"Best ticker {best[0]} ({_money(best[1]['pnl'])}) · "
                f"worst {worst[0]} ({_money(worst[1]['pnl'])})")
        self.extras_label.setText("\n".join(extras))

    def _populate_trades(self):
        trades = self._result.trades
        self.trades_table.setSortingEnabled(False)
        self.trades_table.setRowCount(0)
        for n, t in enumerate(trades, start=1):
            row = self.trades_table.rowCount()
            self.trades_table.insertRow(row)
            values = [
                f"{n:03d}", t.symbol, str(t.entry_date.date()), f"{t.entry_price:.2f}",
                str(t.exit_date.date()), f"{t.exit_price:.2f}",
                f"{t.return_pct:+.2f}", f"{t.pnl:+.2f}", str(t.holding_days),
                "; ".join(t.buy_reasons), "; ".join(t.sell_reasons),
                t.news_headline[:80],
            ]
            color = QColor(theme.BUY if t.pnl > 0 else theme.SELL)
            for col, value in enumerate(values):
                item = QTableWidgetItem()
                item.setData(Qt.DisplayRole, value)
                if col in (6, 7):
                    item.setForeground(color)
                    f = QFont()
                    f.setBold(True)
                    item.setFont(f)
                if col == 0:
                    item.setData(Qt.UserRole, t)
                self.trades_table.setItem(row, col, item)
        self.trades_table.setSortingEnabled(True)

    def _trade_row_selected(self):
        rows = self.trades_table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.trades_table.item(rows[0].row(), 0)
        trade = item.data(Qt.UserRole) if item else None
        if trade is not None:
            self.equity_chart.highlight_trade(trade)

    # ================================================================ replay --
    def _populate_replay(self):
        frames = self._result.replay
        self.replay_slider.blockSignals(True)
        self.replay_slider.setRange(0, max(0, len(frames) - 1))
        self.replay_slider.setValue(max(0, len(frames) - 1))
        self.replay_slider.blockSignals(False)
        self._show_replay_frame(self.replay_slider.value())

    def _step_replay(self, delta):
        self.replay_slider.setValue(self.replay_slider.value() + delta)

    def _show_replay_frame(self, idx):
        if not self._result or not self._result.replay:
            return
        frames = self._result.replay
        idx = max(0, min(idx, len(frames) - 1))
        fr = frames[idx]
        held = ", ".join(fr["positions"]) or "none"
        self.replay_header.setText(
            f"{fr['date']}   ·   Portfolio {_money(fr['equity'])}   ·   "
            f"Cash {_money(fr['cash'])}   ·   Holding: {held}"
        )
        self.replay_actions.setText(
            ("Actions today:  " + ", ".join(fr["actions"])) if fr["actions"] else "No trades today."
        )
        self.replay_table.setRowCount(0)
        for sym, d in sorted(fr["symbols"].items()):
            row = self.replay_table.rowCount()
            self.replay_table.insertRow(row)
            values = [sym, _n(d["close"]), _n(d["ma_short"]), _n(d["ma_long"]),
                      _n(d["rsi"]), "●" if d["buy_vote"] else "", "●" if d["sell_vote"] else "",
                      "✓" if d["held"] else "", d["news"]]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 5 and d["buy_vote"]:
                    item.setForeground(QColor(theme.BUY))
                if col == 6 and d["sell_vote"]:
                    item.setForeground(QColor(theme.SELL))
                self.replay_table.setItem(row, col, item)

    # ================================================================ optimize --
    def _optimize_clicked(self):
        cfg = self.current_config()
        if not cfg.symbols:
            QMessageBox.warning(self, "Optimize", "Add at least one ticker in Setup.")
            return
        try:
            spec = bt_optimizer.GridSpec(
                ma_pairs=_parse_pairs(self.opt_ma.text()),
                rsi_windows=_parse_nums(self.opt_rsi_w.text(), int),
                rsi_oversold=_parse_nums(self.opt_rsi_lo.text(), float),
                rsi_overbought=_parse_nums(self.opt_rsi_hi.text(), float),
                news_importance=_parse_nums(self.opt_news_imp.text(), int),
                news_confidence=_parse_nums(self.opt_news_conf.text(), int),
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Optimize", f"Bad grid value: {exc}")
            return
        n = len(spec.combos(cfg))
        if n == 0:
            QMessageBox.warning(self, "Optimize", "The grid is empty.")
            return
        key = load_state().get("finnhub_api_key", "")
        self.opt_run_btn.setEnabled(False)
        self.opt_pause_btn.setEnabled(True)
        self.opt_cancel_btn.setEnabled(True)
        self.opt_progress.setRange(0, 0)
        self.opt_status.setText(f"0 / {n}")
        self._opt_worker = OptimizeWorker(cfg, spec, key,
                                          self.walk_forward_check.isChecked())
        self._opt_worker.progress.connect(self._on_opt_progress)
        self._opt_worker.status.connect(self.opt_status.setText)
        self._opt_worker.finished_ok.connect(self._on_opt_finished)
        self._opt_worker.failed.connect(self._on_opt_failed)
        self._opt_worker.start()

    def _opt_pause_toggled(self, paused):
        if self._opt_worker is not None:
            self._opt_worker.set_paused(paused)
            self.opt_pause_btn.setText("Resume" if paused else "Pause")

    def _opt_cancel_clicked(self):
        if self._opt_worker is not None:
            self._opt_worker.cancel()

    def _on_opt_progress(self, done, total, eta):
        self.opt_progress.setRange(0, total)
        self.opt_progress.setValue(done)
        eta_txt = f" · ~{int(eta // 60)}m {int(eta % 60)}s left" if eta > 1 else ""
        self.opt_status.setText(f"{done} / {total}{eta_txt}")

    def _reset_opt_ui(self):
        self.opt_run_btn.setEnabled(True)
        self.opt_pause_btn.setEnabled(False)
        self.opt_pause_btn.setChecked(False)
        self.opt_pause_btn.setText("Pause")
        self.opt_cancel_btn.setEnabled(False)
        self.opt_progress.setRange(0, 1)
        self.opt_progress.setValue(0)

    def _on_opt_failed(self, message):
        self._reset_opt_ui()
        self.opt_status.setText(message)

    def _on_opt_finished(self, rows):
        self._reset_opt_ui()
        self._opt_rows = rows
        self.opt_status.setText(f"Top {len(rows)} strategies")
        self.opt_table.setSortingEnabled(False)
        self.opt_table.setRowCount(0)
        for r in rows:
            row = self.opt_table.rowCount()
            self.opt_table.insertRow(row)
            values = [
                r["label"], _num(r.get("return_pct")), _num(r.get("sharpe")),
                _num(r.get("max_dd_pct")), _num(r.get("win_rate_pct")),
                str(r.get("trades", "")), _num(r.get("vs_benchmark_pct")),
                _num(r.get("test_return_pct")),
                ("⚠ overfit" if r.get("overfit") else ("ok" if "overfit" in r else "")),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem()
                item.setData(Qt.DisplayRole, value)
                if col == 0:
                    item.setData(Qt.UserRole, r)
                if col == 8 and r.get("overfit"):
                    item.setForeground(QColor("#eab308"))
                self.opt_table.setItem(row, col, item)
        self.opt_table.setSortingEnabled(True)
        self._refresh_heatmap()

    def _apply_opt_row(self, item):
        first = self.opt_table.item(item.row(), 0)
        r = first.data(Qt.UserRole) if first else None
        if not r:
            return
        cfg = bt_optimizer.apply_combo(self.current_config(), r["combo"])
        self._apply_config(cfg, params_only=True)
        self.views.setCurrentIndex(0)
        self.run_status.setText(f"Loaded parameters: {r['label']} — press Run to test.")

    def _refresh_heatmap(self):
        if not self._opt_rows:
            return
        key, hib = self.heatmap_metric.currentData()
        grid = {}
        xs, ys = set(), set()
        for r in self._opt_rows:
            short, long_ = r["combo"]["ma"]
            xs.add(short)
            ys.add(long_)
            cell = (short, long_)
            v = r.get(key)
            if v is not None and (cell not in grid or (v > grid[cell]) == hib):
                grid[cell] = v
        self.heatmap.set_data(
            sorted(xs), sorted(ys), grid,
            f"MA short × MA long → {self.heatmap_metric.currentText()}",
            higher_is_better=hib,
        )

    # ================================================================ strategies --
    def _refresh_strategies(self):
        entries = bt_store.list_strategies()
        self.strategies_table.setRowCount(0)
        for e in entries:
            row = self.strategies_table.rowCount()
            self.strategies_table.insertRow(row)
            s = e.get("summary", {})
            cfg = BacktestConfig.from_dict(e.get("config", {}))
            values = ["★" if e.get("favorite") else "", e["name"],
                      cfg.describe_params(),
                      _num(s.get("total_return_pct")), _num(s.get("sharpe")),
                      _num(s.get("max_drawdown_pct")), _num(s.get("win_rate_pct")),
                      str(s.get("total_trades", "")),
                      e.get("created", "")[:10]]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if col == 0:
                    item.setData(Qt.UserRole, e["id"])
                    item.setForeground(QColor("#eab308"))
                self.strategies_table.setItem(row, col, item)

    def _selected_strategy_id(self):
        rows = self.strategies_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.strategies_table.item(rows[0].row(), 0)
        return item.data(Qt.UserRole) if item else None

    def _save_strategy(self):
        name, ok = QInputDialog.getText(self, "Save strategy", "Strategy name:")
        if not ok or not name.strip():
            return
        summary = None
        if self._result is not None:
            m = self._result.metrics
            summary = {k: m.get(k) for k in ("total_return_pct", "sharpe",
                                             "max_drawdown_pct", "win_rate_pct",
                                             "total_trades", "cagr_pct")}
        bt_store.save_strategy(name.strip(), self.current_config().to_dict(), summary)
        self._refresh_strategies()

    def _load_strategy(self):
        sid = self._selected_strategy_id()
        if sid is None:
            return
        for e in bt_store.list_strategies():
            if e["id"] == sid:
                self._apply_config(BacktestConfig.from_dict(e["config"]))
                self.views.setCurrentIndex(0)
                self.run_status.setText(f"Loaded strategy “{e['name']}”.")
                return

    def _duplicate_strategy(self):
        sid = self._selected_strategy_id()
        if sid is not None:
            bt_store.duplicate_strategy(sid)
            self._refresh_strategies()

    def _favorite_strategy(self):
        sid = self._selected_strategy_id()
        if sid is not None:
            bt_store.toggle_favorite(sid)
            self._refresh_strategies()

    def _delete_strategy(self):
        sid = self._selected_strategy_id()
        if sid is None:
            return
        if QMessageBox.question(self, "Delete", "Delete this saved strategy?") == QMessageBox.Yes:
            bt_store.delete_strategy(sid)
            self._refresh_strategies()

    # ================================================================ exports --
    def _export_csv(self):
        if not self._require_result():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export trades", "backtest_trades.csv", "CSV (*.csv)")
        if not path:
            return
        rows = [t.to_row() for t in self._result.trades]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["symbol"])
            writer.writeheader()
            writer.writerows(rows)
        self.run_status.setText(f"Exported {len(rows)} trades → {path}")

    def _export_json(self):
        if not self._require_result():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export strategy", "backtest_strategy.json", "JSON (*.json)")
        if not path:
            return
        m = {k: v for k, v in self._result.metrics.items() if k != "drawdown_series"}
        payload = {
            "exported": datetime.datetime.now().isoformat(timespec="seconds"),
            "config": self._result.config.to_dict(),
            "metrics": m,
            "monte_carlo": self._monte,
            "per_symbol": self._result.per_symbol,
            "trades": [t.to_row() for t in self._result.trades],
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        self.run_status.setText(f"Exported strategy → {path}")

    def _export_report(self):
        if not self._require_result():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export report", "backtest_report.txt", "Text (*.txt)")
        if not path:
            return
        m = self._result.metrics
        cfg = self._result.config
        lines = [
            "STONKS BACKTEST REPORT",
            f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}",
            "",
            f"Universe    : {', '.join(cfg.symbols)}   Benchmark: {cfg.benchmark}",
            f"Parameters  : {cfg.describe_params()}",
            f"Capital     : {_money(cfg.starting_capital)}  sizing {cfg.sizing_mode} {cfg.sizing_value:g}",
            f"Costs       : ${cfg.commission:.2f}/side + {cfg.slippage_pct:g}% slippage",
            "",
        ]
        for label, key, fmt in (
            ("Final value", "final_value", _money), ("Total return", "total_return_pct", _pct),
            ("CAGR", "cagr_pct", _pct), ("Benchmark", "benchmark_return_pct", _pct),
            ("Alpha (ann.)", "alpha_pct", _pct), ("Sharpe", "sharpe", _num),
            ("Sortino", "sortino", _num), ("Calmar", "calmar", _num),
            ("Max drawdown", "max_drawdown_pct", _pct), ("Win rate", "win_rate_pct", _pct),
            ("Profit factor", "profit_factor", _num), ("Trades", "total_trades", str),
            ("Exposure", "exposure_pct", _pct), ("Volatility", "volatility_pct", _pct),
        ):
            lines.append(f"{label:<14}: {fmt(m[key])}")
        if self._result.warnings:
            lines += ["", "DATA QUALITY:"] + [f"  ⚠ {w}" for w in self._result.warnings]
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        self.run_status.setText(f"Exported report → {path}")

    def _export_png(self):
        if not self._require_result():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export chart", "equity_curve.png", "PNG (*.png)")
        if not path:
            return
        self.equity_chart.grab().save(path)
        self.run_status.setText(f"Exported chart → {path}")

    def _require_result(self) -> bool:
        if self._result is None:
            QMessageBox.information(self, "Backtest", "Run a backtest first.")
            return False
        return True

    # ================================================================ lifecycle --
    def shutdown(self):
        for worker in (self._worker, self._opt_worker):
            if worker is not None and worker.isRunning():
                worker.cancel()
                worker.wait(3000)


# =============================================================================
# small helpers
# =============================================================================
def _spin(lo, hi, val):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    return s


def _dspin(lo, hi, val, prefix="", suffix="", decimals=2):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    s.setDecimals(decimals)
    if prefix:
        s.setPrefix(prefix)
    if suffix:
        s.setSuffix(suffix)
    return s


def _exec_combo():
    c = QComboBox()
    c.addItem("Next day's open", EXEC_NEXT_OPEN)
    c.addItem("Today's close", EXEC_CLOSE)
    return c


def _set_data(combo: QComboBox, value):
    for i in range(combo.count()):
        if combo.itemData(i) == value:
            combo.setCurrentIndex(i)
            return


def _parse_nums(text, cast):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def _parse_pairs(text):
    pairs = []
    for chunk in text.replace(",", " ").split():
        if "/" in chunk:
            a, b = chunk.split("/", 1)
            pairs.append((int(a), int(b)))
    return pairs


def _money(v) -> str:
    return "—" if v is None else f"${v:,.2f}"


def _pct(v) -> str:
    return "—" if v is None else f"{v:+.2f}%"


def _num(v) -> str:
    if v is None:
        return "—"
    if v == float("inf"):
        return "∞"
    return f"{v:.2f}"


def _n(v):
    return "—" if v is None else v


def _clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()


def _progress_style() -> str:
    return (
        f"QProgressBar {{ background: {theme.SURFACE}; border: 1px solid {theme.BORDER};"
        f" border-radius: 4px; height: 10px; }}"
        f"QProgressBar::chunk {{ background: {theme.GREEN}; border-radius: 3px; }}"
    )
