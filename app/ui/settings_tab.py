from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.storage import DEFAULT_SETTINGS, load_state, save_state
from app.ui import theme


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(theme.hint_label_style())
    label.setWordWrap(True)
    return label


class SettingsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()
        self.reload_from_state()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(12)

        layout.addWidget(
            _hint(
                "The defaults below are sensible for beginners — you can use the app without touching anything here. "
                "Each section explains what it does in plain English."
            )
        )

        # --- General ---
        general_box = QGroupBox("◷  How often to check")
        general_form = QFormLayout(general_box)
        general_form.addRow(_hint("How frequently the bot looks at prices and decides whether to alert you."))
        self.poll_interval = QSpinBox()
        self.poll_interval.setRange(1, 1440)
        self.poll_interval.setSuffix(" min")
        self.poll_interval.setToolTip("Every how many minutes the bot checks your stocks.")
        general_form.addRow("Check every:", self.poll_interval)
        self.market_hours_only = QCheckBox("Only check while the US market is open (9:30–4:00 ET, weekdays)")
        self.market_hours_only.setToolTip("Prices barely move outside market hours, so this saves noise.")
        general_form.addRow(self.market_hours_only)
        layout.addWidget(general_box)

        # --- Moving average ---
        ma_box = QGroupBox("▲  Trend crossover (moving averages)")
        ma_form = QFormLayout(ma_box)
        ma_form.addRow(
            _hint(
                "Compares a stock's short-term trend to its long-term trend. "
                "When the short trend climbs above the long one, that can signal the stock is picking up steam (buy). "
                "When it drops below, momentum may be fading (sell)."
            )
        )
        self.ma_short = QSpinBox()
        self.ma_short.setRange(2, 200)
        self.ma_short.setSuffix(" days")
        self.ma_short.setToolTip("Length of the short-term trend. Smaller = reacts faster but more false alarms.")
        ma_form.addRow("Short-term trend:", self.ma_short)
        self.ma_long = QSpinBox()
        self.ma_long.setRange(3, 400)
        self.ma_long.setSuffix(" days")
        self.ma_long.setToolTip("Length of the long-term trend. Must be bigger than the short-term one.")
        ma_form.addRow("Long-term trend:", self.ma_long)
        self.scan_universe = QCheckBox("Also scan the whole US market for these crossovers (not just my watchlist)")
        self.scan_universe.setToolTip(
            "Checks every NYSE/NASDAQ/AMEX stock for the crossover above, using the "
            "Screener's cached market data. The first market-wide check just learns "
            "each stock's current trend quietly; after that you're alerted only when a "
            "stock actually crosses. Runs about every 15 minutes during market hours.")
        ma_form.addRow(self.scan_universe)
        layout.addWidget(ma_box)

        # --- RSI ---
        rsi_box = QGroupBox("◐  Momentum (RSI)")
        rsi_form = QFormLayout(rsi_box)
        rsi_form.addRow(
            _hint(
                "RSI is a 0–100 \"temperature\" for a stock. Very low = it's been beaten down and might be a bargain (buy). "
                "Very high = it's run up fast and might be due for a breather (sell)."
            )
        )
        self.rsi_window = QSpinBox()
        self.rsi_window.setRange(2, 100)
        self.rsi_window.setSuffix(" days")
        self.rsi_window.setToolTip("How many days of prices go into the calculation. 14 is the standard.")
        rsi_form.addRow("Look-back period:", self.rsi_window)
        self.rsi_oversold = QSpinBox()
        self.rsi_oversold.setRange(1, 49)
        self.rsi_oversold.setToolTip("Alert to BUY when RSI drops to this level or below. 30 is the standard.")
        rsi_form.addRow("\"Bargain\" level (buy at or below):", self.rsi_oversold)
        self.rsi_overbought = QSpinBox()
        self.rsi_overbought.setRange(51, 99)
        self.rsi_overbought.setToolTip("Alert to SELL when RSI rises to this level or above. 70 is the standard.")
        rsi_form.addRow("\"Overheated\" level (sell at or above):", self.rsi_overbought)
        layout.addWidget(rsi_box)

        # --- Analyst ---
        analyst_box = QGroupBox("◎  Wall Street targets")
        analyst_form = QFormLayout(analyst_box)
        analyst_form.addRow(
            _hint(
                "Compares today's price to the average price professional analysts think the stock is worth. "
                "If the price is far below their target, it may be undervalued (buy); far above, overvalued (sell)."
            )
        )
        self.analyst_threshold = QDoubleSpinBox()
        self.analyst_threshold.setRange(1.0, 100.0)
        self.analyst_threshold.setSuffix(" %")
        self.analyst_threshold.setToolTip("How big the gap must be before you get an alert. Bigger = fewer, stronger signals.")
        analyst_form.addRow("Alert when the gap is at least:", self.analyst_threshold)
        layout.addWidget(analyst_box)

        # --- News signals ---
        news_box = QGroupBox("◉  News signals")
        news_form = QFormLayout(news_box)
        news_form.addRow(
            _hint(
                "Scans recent headlines for your stocks (via Finnhub) and scores each as "
                "BUY / SELL / HOLD using a quantitative rubric — event type, fundamental "
                "impact, market surprise, source credibility, and hard numbers vs. hype."
            )
        )

        self.news_enabled = QCheckBox("Scan the news and raise signals")
        news_form.addRow(self.news_enabled)

        key_row = QHBoxLayout()
        self.finnhub_key = QLineEdit()
        self.finnhub_key.setEchoMode(QLineEdit.Password)
        self.finnhub_key.setPlaceholderText("Finnhub API key")
        self.finnhub_key.setToolTip("Get a free key at finnhub.io. Stored only on this Mac, never uploaded.")
        key_test_btn = QPushButton("Test")
        key_test_btn.setToolTip("Check that the key works against Finnhub.")
        key_test_btn.clicked.connect(self._test_finnhub_key)
        key_row.addWidget(self.finnhub_key, stretch=1)
        key_row.addWidget(key_test_btn)
        news_form.addRow("Finnhub API key:", key_row)

        self.news_backend = QComboBox()
        # userData carries the stored value; label is the friendly name.
        self.news_backend.addItem("Rule-based (fast, offline, no setup)", "rule_based")
        self.news_backend.addItem("Local LLM via Ollama (deeper reading)", "local_llm")
        self.news_backend.setToolTip(
            "Rule-based runs instantly with no dependencies. Local LLM sends each "
            "article to a model running on this Mac via Ollama for a more nuanced read, "
            "falling back to rule-based whenever Ollama isn't running."
        )
        news_form.addRow("Analysis engine:", self.news_backend)

        llm_row = QHBoxLayout()
        self.news_llm_model = QLineEdit()
        self.news_llm_model.setPlaceholderText("gemma4:12b")
        self.news_llm_model.setToolTip("Ollama model tag to use when the Local LLM engine is selected.")
        llm_test_btn = QPushButton("Check")
        llm_test_btn.setToolTip("Check whether Ollama is running and this model is pulled (starts it if needed).")
        llm_test_btn.clicked.connect(self._test_llm_backend)
        llm_stop_btn = QPushButton("Stop")
        llm_stop_btn.setProperty("danger", True)
        llm_stop_btn.setToolTip("Shut down the local Ollama server now, freeing its memory.")
        llm_stop_btn.clicked.connect(self._stop_llm_backend)
        llm_row.addWidget(self.news_llm_model, stretch=1)
        llm_row.addWidget(llm_test_btn)
        llm_row.addWidget(llm_stop_btn)
        news_form.addRow("Local model:", llm_row)
        news_form.addRow(
            _hint(
                "Ollama only runs while needed: Stonks starts it automatically the first "
                "time the Local LLM engine is used, and shuts it down again when you quit "
                "the app (if Stonks was the one that started it) or press \"Stop\" above."
            )
        )

        self.news_min_importance = QSpinBox()
        self.news_min_importance.setRange(0, 100)
        self.news_min_importance.setToolTip("A news item must score at least this important (0–100) to fire a BUY/SELL.")
        news_form.addRow("Min. importance to alert:", self.news_min_importance)

        self.news_min_confidence = QSpinBox()
        self.news_min_confidence.setRange(0, 100)
        self.news_min_confidence.setToolTip("Minimum confidence (0–100) before a news item fires a BUY/SELL.")
        news_form.addRow("Min. confidence to alert:", self.news_min_confidence)

        self.news_lookback = QSpinBox()
        self.news_lookback.setRange(1, 30)
        self.news_lookback.setSuffix(" days")
        self.news_lookback.setToolTip("How far back to pull headlines on each scan.")
        news_form.addRow("Look back:", self.news_lookback)
        layout.addWidget(news_box)

        # --- Buttons ---
        button_row = QHBoxLayout()
        reset_btn = QPushButton("Reset to Recommended")
        reset_btn.setToolTip("Put every setting back to the beginner-friendly defaults (you still need to press Save).")
        reset_btn.clicked.connect(self._reset_to_defaults)
        button_row.addWidget(reset_btn)
        button_row.addStretch()
        save_btn = QPushButton("Save Settings")
        save_btn.setProperty("primary", True)
        save_btn.clicked.connect(self.save_to_state)
        button_row.addWidget(save_btn)
        layout.addLayout(button_row)
        layout.addStretch()

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _apply_settings_values(self, settings: dict):
        self.poll_interval.setValue(settings["poll_interval_minutes"])
        self.market_hours_only.setChecked(settings["market_hours_only"])
        self.ma_short.setValue(settings["ma_short_window"])
        self.ma_long.setValue(settings["ma_long_window"])
        self.scan_universe.setChecked(settings.get("scan_universe", False))
        self.rsi_window.setValue(settings["rsi_window"])
        self.rsi_oversold.setValue(settings["rsi_oversold"])
        self.rsi_overbought.setValue(settings["rsi_overbought"])
        self.analyst_threshold.setValue(settings["analyst_threshold_pct"])
        self.news_enabled.setChecked(settings.get("news_enabled", True))
        idx = self.news_backend.findData(settings.get("news_backend", "rule_based"))
        self.news_backend.setCurrentIndex(max(0, idx))
        self.news_llm_model.setText(settings.get("news_llm_model", "gemma4:12b"))
        self.news_min_importance.setValue(settings.get("news_min_importance", 70))
        self.news_min_confidence.setValue(settings.get("news_min_confidence", 75))
        self.news_lookback.setValue(settings.get("news_lookback_days", 7))

    def reload_from_state(self):
        state = load_state()
        self._apply_settings_values(state["settings"])
        # API key lives at the top level of state, not under settings.
        self.finnhub_key.setText(state.get("finnhub_api_key", ""))

    def _reset_to_defaults(self):
        self._apply_settings_values(DEFAULT_SETTINGS)

    def _test_finnhub_key(self):
        from app.news_data import verify_api_key

        key = self.finnhub_key.text().strip()
        if not key:
            QMessageBox.warning(self, "No key", "Enter a Finnhub API key first.")
            return
        if verify_api_key(key):
            QMessageBox.information(self, "Finnhub", "✓ Key works — Finnhub responded successfully.")
        else:
            QMessageBox.warning(
                self, "Finnhub",
                "Couldn't authenticate with that key. Double-check it at finnhub.io "
                "and make sure you're online.",
            )

    def _test_llm_backend(self):
        from app.news_llm import is_available
        from app.ollama_manager import ollama_manager

        state = load_state()
        url = state["settings"].get("news_llm_url", "http://localhost:11434")
        model = self.news_llm_model.text().strip() or "gemma4:12b"

        if not ollama_manager.is_server_up(url):
            started = ollama_manager.start(url)
            if not started:
                QMessageBox.warning(
                    self, "Local LLM",
                    "Couldn't start Ollama automatically. Make sure it's installed "
                    "(`brew install ollama`) and try again, or start it yourself with "
                    "`ollama serve`.",
                )
                return

        if is_available(url, model):
            QMessageBox.information(self, "Local LLM", f"✓ Ollama is running and '{model}' is available.")
        else:
            QMessageBox.warning(
                self, "Local LLM",
                f"Ollama is running but '{model}' isn't pulled yet. Run "
                f"'ollama pull {model}' in Terminal.\n\n"
                "News analysis will use the rule-based engine until then.",
            )

    def _stop_llm_backend(self):
        from app.ollama_manager import ollama_manager

        count = ollama_manager.stop_any()
        if count:
            QMessageBox.information(self, "Local LLM", "Ollama has been stopped.")
        else:
            QMessageBox.information(self, "Local LLM", "Ollama wasn't running.")

    def save_to_state(self):
        if self.ma_short.value() >= self.ma_long.value():
            QMessageBox.warning(
                self, "Check your settings", "The short-term trend must be fewer days than the long-term trend."
            )
            return
        if self.rsi_oversold.value() >= self.rsi_overbought.value():
            QMessageBox.warning(
                self, "Check your settings", "The \"bargain\" level must be lower than the \"overheated\" level."
            )
            return

        state = load_state()
        state["settings"].update(
            {
                "poll_interval_minutes": self.poll_interval.value(),
                "market_hours_only": self.market_hours_only.isChecked(),
                "ma_short_window": self.ma_short.value(),
                "ma_long_window": self.ma_long.value(),
                "scan_universe": self.scan_universe.isChecked(),
                "rsi_window": self.rsi_window.value(),
                "rsi_oversold": self.rsi_oversold.value(),
                "rsi_overbought": self.rsi_overbought.value(),
                "analyst_threshold_pct": self.analyst_threshold.value(),
                "news_enabled": self.news_enabled.isChecked(),
                "news_backend": self.news_backend.currentData(),
                "news_llm_model": self.news_llm_model.text().strip() or "gemma4:12b",
                "news_min_importance": self.news_min_importance.value(),
                "news_min_confidence": self.news_min_confidence.value(),
                "news_lookback_days": self.news_lookback.value(),
            }
        )
        state["finnhub_api_key"] = self.finnhub_key.text().strip()
        save_state(state)
        QMessageBox.information(self, "Saved", "Settings saved. They take effect on the next check.")
