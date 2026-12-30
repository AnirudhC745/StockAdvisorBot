# StockAdvisorBot (Stonks)

A desktop stock analysis, screening, signal alerting, and backtesting application built with **PySide6**, **yfinance**, **pandas**, and **NumPy**.

## Features

- **Portfolio & Watchlist (`Portfolio` / `Search`)** — Track holdings and watched tickers, import portfolios (including macOS Vision OCR support), and monitor real-time quotes.
- **Technical Screener (`Screener`)** — Compute deterministic technical indicators (SMA, EMA, RSI, MACD, ATR, ADX, Bollinger Bands, Keltner Channels, Donchian, Ichimoku, VWAP, OBV, beta, drawdown, and composite technical score) with preset and custom filters.
- **Interactive Charts (`Charts`)** — Inspect ticker history, detail charts, and side-by-side comparisons.
- **Buy/Sell Signal Engine (`Signals`)** — Polls watched symbols on a schedule and triggers transition-based alerts across Moving Average Crossover, RSI Overbought/Oversold, and Analyst Target Price strategies.
- **News & Discovery (`News` / `Discover`)** — Fetches and ranks ticker news with optional local LLM sentiment/relevance analysis via Ollama.
- **Event-Driven Backtester (`Backtest`)** — Deterministic no-look-ahead portfolio simulator with configurable position sizing, slippage, commissions, risk exits (stop loss, take profit, trailing stop, max hold), benchmark comparison, regime breakdown, and parameter optimization.

## Project Structure

```text
app/
├── main.py                # PySide6 application entry point
├── data.py                # Market data fetching (yfinance) & core indicators (SMA, RSI)
├── strategies.py          # Transition-based buy/sell signal strategies
├── poller.py              # Scheduled quote polling worker
├── news_*.py              # News ingestion, relevance filtering & optional Ollama analysis
├── backtest/              # Event-driven backtest engine, metrics, signals, optimizer
├── screener/              # Technical indicators, filters, presets, scanner & universe
└── ui/                    # PySide6 desktop tabs, charts & theming
tests/                     # Unit tests for strategies, indicators, and backtest metrics
```

## Setup & Usage

### Prerequisites

- Python 3.11+
- macOS (required for `pyobjc-framework-Vision` / `pyobjc-framework-Quartz` OCR features; core indicator, strategy, and backtest modules are cross-platform)

### Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run the Application

```bash
./run.sh
# or
python -m app.main
```

### Run Tests

```bash
pip install pytest
pytest
```

## Disclaimer

This software is for educational and personal research purposes only and does not constitute financial advice.

## License

Licensed under the [MIT License](LICENSE).
