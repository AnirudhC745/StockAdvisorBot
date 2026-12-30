import pandas as pd
import pytest

from app.backtest.config import BacktestConfig
from app.backtest.engine import Trade
from app.backtest.metrics import _drawdown, compute_metrics, regime_breakdown


def test_backtest_config_round_trip():
    cfg = BacktestConfig(symbols=["AAPL", "MSFT"], starting_capital=25_000.0, ma_short_window=10)
    restored = BacktestConfig.from_dict({**cfg.to_dict(), "unknown_extra_key": 123})
    assert restored == cfg
    assert "MA 10/50" in cfg.describe_params()


def test_drawdown_and_recovery():
    equity = pd.Series([100.0, 120.0, 90.0, 105.0, 120.0, 130.0])
    dd, max_dd, longest, recovery = _drawdown(equity)
    assert max_dd == pytest.approx(-25.0)
    assert longest == 2
    assert recovery == 2
    assert dd.iloc[-1] == pytest.approx(0.0)


def test_compute_metrics_and_regime_breakdown():
    dates = pd.bdate_range("2025-01-01", periods=120)
    equity = pd.Series([10_000.0 * (1.001**i) for i in range(120)], index=dates)
    benchmark = pd.Series([100.0 * (1.0015**i) for i in range(120)], index=dates)
    daily = pd.DataFrame(
        {
            "equity": equity,
            "cash": equity * 0.25,
            "exposure": 0.75,
            "benchmark": benchmark,
        },
        index=dates,
    )
    trades = [
        Trade(
            symbol="AAPL",
            entry_date=dates[5],
            entry_price=100.0,
            shares=10.0,
            buy_reasons=["MA"],
            exit_date=dates[15],
            exit_price=110.0,
            sell_reasons=["TP"],
            pnl=100.0,
            return_pct=10.0,
            holding_days=10,
        ),
        Trade(
            symbol="MSFT",
            entry_date=dates[20],
            entry_price=200.0,
            shares=5.0,
            buy_reasons=["RSI"],
            exit_date=dates[30],
            exit_price=190.0,
            sell_reasons=["SL"],
            pnl=-50.0,
            return_pct=-5.0,
            holding_days=10,
        ),
    ]
    cfg = BacktestConfig(starting_capital=10_000.0)

    metrics = compute_metrics(daily, trades, cfg)
    assert metrics["total_trades"] == 2
    assert metrics["win_rate_pct"] == pytest.approx(50.0)
    assert metrics["profit_factor"] == pytest.approx(2.0)
    assert metrics["max_drawdown_pct"] == pytest.approx(0.0)
    assert metrics["exposure_pct"] == pytest.approx(75.0)
    assert metrics["benchmark_return_pct"] > 0

    regimes = regime_breakdown(daily)
    assert regimes is not None
    assert set(regimes.keys()) == {"bull", "bear", "sideways"}
    assert sum(r["days"] for r in regimes.values()) == 120
