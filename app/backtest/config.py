"""Backtest configuration: every knob a run needs, in one serializable object.

Defaults mirror the live Settings page (via from_settings) so "backtest my
current setup" is the zero-config path, while every field can be overridden
per-run from the Backtest tab.
"""

from dataclasses import asdict, dataclass, field

from app.strategies import ANALYST, MOVING_AVERAGE, RSI

NEWS = "news"  # strategy id for the news engine inside the backtester
INTEL = "intel"  # M15: composite intel-score threshold strategy

STRATEGY_IDS = [MOVING_AVERAGE, RSI, NEWS, ANALYST, INTEL]

COST_FIXED = "fixed"          # legacy: flat slippage_pct on every fill
COST_LIQUIDITY = "liquidity"  # M15: spread+slippage bps by liquidity bucket

COMBINE_ANY = "any"          # any enabled strategy fires => trade
COMBINE_ALL = "all"          # every enabled strategy must agree that day
COMBINE_WEIGHTED = "weighted"  # sum of weights of firing strategies >= min

EXEC_NEXT_OPEN = "next_open"   # realistic default: act on tomorrow's open
EXEC_CLOSE = "close"           # act on today's close (assumes MOC order)


@dataclass
class BacktestConfig:
    # --- universe & period ---
    symbols: list = field(default_factory=list)
    benchmark: str = "SPY"
    years: float = 3.0            # 0 = maximum available history

    # --- capital & sizing ---
    starting_capital: float = 10_000.0
    sizing_mode: str = "pct"      # "all" | "dollar" | "pct"
    sizing_value: float = 25.0    # $ for "dollar", % of equity for "pct"
    max_positions: int = 4
    cooldown_days: int = 0        # days to wait after exiting a symbol

    # --- costs & execution ---
    commission: float = 0.0       # $ per side
    slippage_pct: float = 0.05    # % applied against you on each fill
    #: "fixed" reproduces every pre-M15 backtest exactly; "liquidity"
    #: prices each fill by the symbol's trailing dollar-volume bucket.
    cost_model: str = COST_FIXED
    buy_execution: str = EXEC_NEXT_OPEN
    sell_execution: str = EXEC_NEXT_OPEN

    # --- buy rules ---
    buy_strategies: list = field(default_factory=lambda: [MOVING_AVERAGE, RSI])
    combine_mode: str = COMBINE_ANY
    weights: dict = field(default_factory=lambda: {
        MOVING_AVERAGE: 1.0, RSI: 1.0, NEWS: 1.0, ANALYST: 1.0, INTEL: 1.0,
    })
    min_score: float = 1.0        # for COMBINE_WEIGHTED

    # --- sell rules (signal-based mirrors of the buy side) ---
    sell_strategies: list = field(default_factory=lambda: [MOVING_AVERAGE, RSI])
    sell_combine_mode: str = COMBINE_ANY
    # --- sell rules (risk exits; 0 disables each) ---
    max_holding_days: int = 0
    stop_loss_pct: float = 0.0
    take_profit_pct: float = 0.0
    trailing_stop_pct: float = 0.0

    # --- strategy parameters (defaults come from Settings) ---
    ma_short_window: int = 20
    ma_long_window: int = 50
    rsi_window: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    analyst_threshold_pct: float = 10.0
    news_min_importance: int = 70
    news_min_confidence: int = 75
    # Intel score-threshold strategy (M15): hysteresis mirrors the live
    # SignalPolicy (enter high, exit lower), edge-triggered like MA.
    intel_enter_score: float = 80.0
    intel_exit_score: float = 70.0
    #: a score older than this many trading days no longer votes
    intel_max_stale_days: int = 5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BacktestConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def params_key(self) -> tuple:
        """Hashable identity of the *strategy parameters* (not the portfolio
        settings) — the cache key for computed indicator frames."""
        return (
            self.ma_short_window, self.ma_long_window, self.rsi_window,
            round(self.rsi_oversold, 4), round(self.rsi_overbought, 4),
            round(self.analyst_threshold_pct, 4),
            self.news_min_importance, self.news_min_confidence,
            round(self.intel_enter_score, 4), round(self.intel_exit_score, 4),
            self.intel_max_stale_days,
        )

    def describe_params(self) -> str:
        parts = []
        if MOVING_AVERAGE in set(self.buy_strategies) | set(self.sell_strategies):
            parts.append(f"MA {self.ma_short_window}/{self.ma_long_window}")
        if RSI in set(self.buy_strategies) | set(self.sell_strategies):
            parts.append(
                f"RSI {self.rsi_window} ({self.rsi_oversold:.0f}/{self.rsi_overbought:.0f})"
            )
        if NEWS in set(self.buy_strategies) | set(self.sell_strategies):
            parts.append(f"News ≥{self.news_min_importance}/{self.news_min_confidence}")
        if ANALYST in set(self.buy_strategies) | set(self.sell_strategies):
            parts.append(f"Analyst ±{self.analyst_threshold_pct:.0f}%")
        if INTEL in set(self.buy_strategies) | set(self.sell_strategies):
            parts.append(f"Intel ≥{self.intel_enter_score:.0f}"
                         f"/≤{self.intel_exit_score:.0f}")
        return " · ".join(parts) or "no strategies"


def config_from_settings(state: dict) -> BacktestConfig:
    """Seed a config from the live app state: current Settings-page values,
    and the user's holdings+watchlist as the default universe."""
    settings = state.get("settings", {})
    from app.storage import watchlist_symbols

    symbols = sorted(
        {h["symbol"] for h in state.get("holdings", [])}
        | set(watchlist_symbols(state))
    )
    return BacktestConfig(
        symbols=symbols,
        ma_short_window=int(settings.get("ma_short_window", 20)),
        ma_long_window=int(settings.get("ma_long_window", 50)),
        rsi_window=int(settings.get("rsi_window", 14)),
        rsi_oversold=float(settings.get("rsi_oversold", 30)),
        rsi_overbought=float(settings.get("rsi_overbought", 70)),
        analyst_threshold_pct=float(settings.get("analyst_threshold_pct", 10.0)),
        news_min_importance=int(settings.get("news_min_importance", 70)),
        news_min_confidence=int(settings.get("news_min_confidence", 75)),
    )
