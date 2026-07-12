"""Background thread that periodically checks portfolio symbols against all
strategies and raises notifications on state transitions.

State (portfolio/settings/alert history) is read from and written back to
disk via app.storage on every poll cycle, rather than shared as an in-memory
object with the UI thread -- simpler and safe across threads at a 5-minute
polling cadence.
"""

import datetime
import threading
from zoneinfo import ZoneInfo

from PySide6.QtCore import QThread, Signal

from app.data import fetch_quote
from app.notifier import send_macos_notification
from app.storage import load_state, save_state, watchlist_symbols
from app.strategies import STRATEGY_LABELS, run_all_strategies

EASTERN = ZoneInfo("America/New_York")


def is_market_hours(now: datetime.datetime | None = None) -> bool:
    now = (now or datetime.datetime.now(tz=EASTERN)).astimezone(EASTERN)
    if now.weekday() >= 5:  # Saturday, Sunday
        return False
    open_time = now.replace(hour=9, minute=30, second=0, microsecond=0)
    close_time = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_time <= now <= close_time


class PollerThread(QThread):
    alert_triggered = Signal(dict)
    status_message = Signal(str)
    poll_completed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except Exception as exc:  # noqa: BLE001 - keep the poll loop alive
                self.status_message.emit(f"Poll error: {exc}")

            state = load_state()
            interval_seconds = max(60, state["settings"]["poll_interval_minutes"] * 60)
            self._wake_event.wait(timeout=interval_seconds)
            self._wake_event.clear()

    def check_now(self):
        """Wake the loop immediately for an out-of-cycle manual check."""
        self._wake_event.set()

    def stop(self):
        self._stop_event.set()
        self._wake_event.set()

    def _poll_once(self):
        state = load_state()
        settings = state["settings"]

        if settings.get("market_hours_only") and not is_market_hours():
            self.status_message.emit("Market closed - skipping poll")
            return

        symbols = sorted({h["symbol"] for h in state["holdings"]} | set(watchlist_symbols(state)))
        if not symbols:
            self.status_message.emit("No symbols in portfolio or watchlist")
            return

        self.status_message.emit(f"Checking {len(symbols)} symbol(s)...")

        for symbol in symbols:
            quote = fetch_quote(symbol)
            if quote is None:
                continue

            for reading in run_all_strategies(quote, settings):
                key = f"{reading.symbol}:{reading.strategy}"
                previous_state = state["last_strategy_state"].get(key)
                state["last_strategy_state"][key] = reading.state

                if reading.action and reading.state != previous_state:
                    alert = {
                        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                        "symbol": reading.symbol,
                        "strategy": reading.strategy,
                        "strategy_label": STRATEGY_LABELS[reading.strategy],
                        "action": reading.action,
                        "message": reading.message,
                    }
                    state["alert_history"].insert(0, alert)
                    state["alert_history"] = state["alert_history"][:500]
                    self.alert_triggered.emit(alert)
                    send_macos_notification(
                        title=f"{reading.action}: {reading.symbol}",
                        subtitle=STRATEGY_LABELS[reading.strategy],
                        message=reading.message,
                    )

        save_state(state)
        self.status_message.emit("Last checked: " + datetime.datetime.now().strftime("%H:%M:%S"))
        self.poll_completed.emit()
