"""Background thread that periodically checks portfolio symbols against all
strategies and raises notifications on state transitions.

State (portfolio/settings/alert history) is read from and written back to
disk via app.storage on every poll cycle, rather than shared as an in-memory
object with the UI thread -- simpler and safe across threads at a 5-minute
polling cadence.
"""

import datetime
import logging
import threading
import time
from zoneinfo import ZoneInfo

from PySide6.QtCore import QThread, Signal

from app.data import QuoteData, fetch_quote
from app.notifier import send_macos_notification
from app.storage import load_state, save_state, watchlist_symbols
from app.strategies import (
    MOVING_AVERAGE,
    STRATEGY_LABELS,
    moving_average_crossover,
    run_all_strategies,
)

log = logging.getLogger(__name__)

EASTERN = ZoneInfo("America/New_York")

# Market-wide crossover sweep runs at most this often, independent of the
# (usually shorter) watchlist poll cadence: the screener bar cache is trusted
# for ~15 min, so scanning more frequently only re-computes identical states.
UNIVERSE_SCAN_INTERVAL_SECONDS = 15 * 60
# A volatile open can flip hundreds of stocks at once; send at most this many
# individual notifications per sweep and fold the rest into one summary, so the
# market-wide scan can never turn into a notification flood. Every transition is
# still recorded in the Alerts tab regardless.
UNIVERSE_NOTIFY_CAP = 12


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
        if not symbols and not settings.get("scan_universe"):
            self.status_message.emit("No symbols in portfolio or watchlist")
            return

        if symbols:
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

        # Market-wide crossover sweep (opt-in), reusing the watchlist's already
        # updated state dict so a watched symbol isn't alerted twice this cycle.
        if settings.get("scan_universe"):
            self._poll_universe(state, settings)

        # Intel-score alerts (opt-in): consume the platform's latest persisted
        # composite scores for holdings/watchlist symbols — a cheap PIT read,
        # never a sweep. Hysteresis + persistence live in SignalPolicy.
        if settings.get("intel_alerts_enabled"):
            self._check_intel_signals(state, settings, symbols)

        save_state(state)
        self.status_message.emit("Last checked: " + datetime.datetime.now().strftime("%H:%M:%S"))
        self.poll_completed.emit()

    def _check_intel_signals(self, state: dict, settings: dict, symbols: list):
        """Edge-triggered intel-score alerts for watched symbols, from the
        latest persisted sweep. Failures never break the poll loop."""
        try:
            import math

            import pandas as pd

            from app.intel.data.pit import PointInTimeStore
            from app.intel.decision.signals import SignalPolicy
            from app.storage import APP_SUPPORT_DIR

            if not symbols:
                return
            pit = PointInTimeStore(APP_SUPPORT_DIR / "intel")
            frame = pit.as_of("scores", datetime.date.today(), key="composite")
            if frame is None or "intel_score" not in frame.columns:
                return
            scores = {s: float(frame.loc[s, "intel_score"]) for s in symbols
                      if s in frame.index
                      and math.isfinite(float(frame.loc[s, "intel_score"]))}
            if not scores:
                return
            policy = SignalPolicy(
                enter_score=float(settings.get("intel_enter_score", 80.0)),
                exit_score=float(settings.get("intel_exit_score", 70.0)),
                min_persistence=int(settings.get("intel_min_persistence", 2)))
            ideas, new_states = policy.evaluate(
                scores, state.get("intel_signal_state", {}), pd.Timestamp.now())
            state["intel_signal_state"] = new_states
            for idea in ideas:
                alert = {
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "symbol": idea.symbol,
                    "strategy": "intel_score",
                    "strategy_label": "Intel Score",
                    "action": "BUY" if idea.side == "enter" else "SELL",
                    "message": idea.summary,
                }
                state["alert_history"].insert(0, alert)
                state["alert_history"] = state["alert_history"][:500]
                self.alert_triggered.emit(alert)
                send_macos_notification(
                    title=f"{alert['action']}: {idea.symbol}",
                    subtitle="Intel Score",
                    message=idea.summary,
                )
        except Exception:  # noqa: BLE001 — alerts are a bonus, polling is the job
            log.exception("Intel-score alert pass failed")

    def _poll_universe(self, state: dict, settings: dict):
        """Sweep the whole US market for the trend crossover, off the screener's
        cached universe bars. First time a symbol is seen its trend is recorded
        silently (no alert), so enabling this never dumps thousands of alerts;
        after that, only genuine crossovers notify. Notifications are capped per
        sweep (see UNIVERSE_NOTIFY_CAP); every crossover still lands in Alerts."""
        now = time.time()
        last = state.get("last_universe_scan_ts", 0) or 0
        if now - last < UNIVERSE_SCAN_INTERVAL_SECONDS:
            return

        from app.screener import scanner  # lazy: pulls pandas/yfinance stack

        last_state = state["last_strategy_state"]
        buys: list[dict] = []
        sells: list[dict] = []
        checked = 0
        self.status_message.emit("Scanning the whole market for crossovers…")

        try:
            stream = scanner.stream_universe_bars(cancel_cb=self._stop_event.is_set)
            for identity, bars in stream:
                symbol = identity["symbol"]
                quote = QuoteData(symbol=symbol, price=None, history=bars,
                                  target_mean_price=None, recommendation_key=None)
                reading = moving_average_crossover(quote, settings)
                if reading is None:
                    continue
                checked += 1
                key = f"{symbol}:{MOVING_AVERAGE}"
                previous = last_state.get(key)
                last_state[key] = reading.state

                # Seed silently on first sight; only alert on a real transition.
                if previous is None or reading.state == previous or not reading.action:
                    continue

                alert = {
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "symbol": symbol,
                    "strategy": MOVING_AVERAGE,
                    "strategy_label": STRATEGY_LABELS[MOVING_AVERAGE],
                    "action": reading.action,
                    "message": reading.message + "  ·  market-wide scan",
                    "scope": "market",
                }
                state["alert_history"].insert(0, alert)
                (buys if reading.action == "BUY" else sells).append(alert)
                self.alert_triggered.emit(alert)
        except scanner.ScanCancelled:
            return  # app quitting mid-sweep; state saved by the caller
        except Exception as exc:  # noqa: BLE001 - one bad sweep can't kill polling
            self.status_message.emit(f"Market scan error: {exc}")
            return

        state["alert_history"] = state["alert_history"][:500]
        state["last_universe_scan_ts"] = now
        self._notify_universe(buys, sells)
        self.status_message.emit(
            f"Market scan: {len(buys)} buy / {len(sells)} sell across {checked:,} stocks")

    def _notify_universe(self, buys: list[dict], sells: list[dict]):
        """Send up to UNIVERSE_NOTIFY_CAP individual alerts, then one summary for
        the overflow, so a market-wide flip can't flood Notification Center."""
        alerts = buys + sells
        for alert in alerts[:UNIVERSE_NOTIFY_CAP]:
            send_macos_notification(
                title=f"{alert['action']}: {alert['symbol']} (market)",
                subtitle=STRATEGY_LABELS[MOVING_AVERAGE],
                message=alert["message"],
            )
        overflow = len(alerts) - UNIVERSE_NOTIFY_CAP
        if overflow > 0:
            send_macos_notification(
                title=f"+{overflow} more market crossovers",
                subtitle="Trend crossover · market-wide",
                message=f"{len(buys)} buy / {len(sells)} sell signals this sweep — "
                        "see the Alerts tab for the full list.",
            )
