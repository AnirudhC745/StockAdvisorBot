"""Declarative filter registry + vectorized filtering over the snapshot table.

Every filter is a FilterDef. The UI renders each one from its definition
(Finviz-style dropdown of named ranges, plus a Custom min/max), and
apply_filters() turns the active selections into one boolean mask over the
snapshot DataFrame -- unlimited filters combine with AND, all vectorized.

An active filter selection is stored as a plain dict so it can live in
state.json presets:
    {"kind": "preset",  "choice": "Over 50"}
    {"kind": "custom",  "min": 5.0, "max": 20.0}      (either bound optional)
    {"kind": "choice",  "values": ["Technology", ...]} (categorical)
    {"kind": "flag",    "value": True}                 (boolean columns)

A filter whose column is missing or entirely NaN in the current snapshot is
reported unavailable so the UI can disable it (yfinance simply doesn't have
some Finviz fields; they come alive automatically if a richer provider fills
the column later).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# (label shown in the dropdown, min, max) -- None = unbounded.
Range = tuple[str, float | None, float | None]

_M = 1e6
_B = 1e9


@dataclass(frozen=True)
class FilterDef:
    key: str                 # stable id, also the preset-storage key
    label: str               # UI label
    category: str            # panel section
    column: str              # snapshot column it reads
    kind: str = "range"      # "range" | "choice" | "flag"
    ranges: tuple = ()       # named presets for kind="range"
    unit: str = ""           # suffix shown on custom spin boxes ("%", "$", "x")
    scale: float = 1.0       # custom-input multiplier (1e6 for "millions")
    description: str = ""    # tooltip


def _ranges_over_under(values, fmt="{:g}", over="Over", under="Under") -> tuple:
    out = []
    for v in values:
        out.append((f"{over} {fmt.format(v)}", v, None))
    for v in values:
        out.append((f"{under} {fmt.format(v)}", None, v))
    return tuple(out)


CATEGORY_ORDER = [
    "Price", "Volume", "Market Cap & Liquidity", "Volatility & Risk",
    "Technical", "Trend", "Momentum", "Company", "News & Analysts",
]

FILTERS: list[FilterDef] = [
    # ---------------- Price ----------------
    FilterDef("price", "Price", "Price", "price", ranges=(
        ("Under $1", None, 1), ("Under $5", None, 5), ("Under $10", None, 10),
        ("Under $20", None, 20), ("Under $50", None, 50),
        ("Over $1", 1, None), ("Over $5", 5, None), ("Over $10", 10, None),
        ("Over $20", 20, None), ("Over $50", 50, None), ("Over $100", 100, None),
        ("Over $200", 200, None),
        ("$1 to $5", 1, 5), ("$5 to $20", 5, 20), ("$20 to $100", 20, 100),
        ("$100 to $500", 100, 500),
    ), unit="$"),
    FilterDef("prev_close", "Previous close", "Price", "prev_close", ranges=(
        _ranges_over_under([1, 5, 10, 20, 50, 100], "${:g}")), unit="$"),
    FilterDef("change_pct", "Change today", "Price", "change_pct", ranges=(
        ("Up", 0.001, None), ("Up 2%+", 2, None), ("Up 5%+", 5, None), ("Up 10%+", 10, None),
        ("Up 20%+", 20, None),
        ("Down", None, -0.001), ("Down 2%+", None, -2), ("Down 5%+", None, -5),
        ("Down 10%+", None, -10), ("Down 20%+", None, -20),
        ("Flat (±1%)", -1, 1),
    ), unit="%"),
    FilterDef("gap_pct", "Gap", "Price", "gap_pct", ranges=(
        ("Gap up", 0.001, None), ("Gap up 2%+", 2, None), ("Gap up 5%+", 5, None),
        ("Gap down", None, -0.001), ("Gap down 2%+", None, -2), ("Gap down 5%+", None, -5),
    ), unit="%"),

    # ---------------- Volume ----------------
    FilterDef("avg_volume", "Average volume (3mo)", "Volume", "avg_volume", ranges=(
        ("Over 50K", 50e3, None), ("Over 100K", 100e3, None), ("Over 500K", 500e3, None),
        ("Over 1M", 1e6, None), ("Over 5M", 5e6, None), ("Over 10M", 10e6, None),
        ("Under 100K", None, 100e3), ("Under 1M", None, 1e6),
    ), scale=1e3, unit="K sh"),
    FilterDef("volume", "Volume today", "Volume", "volume", ranges=(
        ("Over 100K", 100e3, None), ("Over 500K", 500e3, None), ("Over 1M", 1e6, None),
        ("Over 5M", 5e6, None), ("Over 10M", 10e6, None), ("Over 50M", 50e6, None),
    ), scale=1e3, unit="K sh"),
    FilterDef("rel_volume", "Relative volume", "Volume", "rel_volume", ranges=(
        ("Over 0.5x", 0.5, None), ("Over 1x", 1, None), ("Over 1.5x", 1.5, None),
        ("Over 2x", 2, None), ("Over 3x", 3, None), ("Over 5x", 5, None),
        ("Over 10x", 10, None),
        ("Under 1x", None, 1), ("Under 0.5x", None, 0.5),
    ), unit="x"),
    FilterDef("dollar_volume", "Dollar volume", "Volume", "dollar_volume", ranges=(
        ("Over $1M", 1 * _M, None), ("Over $10M", 10 * _M, None),
        ("Over $100M", 100 * _M, None), ("Over $1B", _B, None),
    ), scale=_M, unit="M$"),

    # ---------------- Market cap & liquidity ----------------
    FilterDef("market_cap", "Market cap", "Market Cap & Liquidity", "market_cap", ranges=(
        ("Nano (<$50M)", None, 50 * _M), ("Micro ($50M-$300M)", 50 * _M, 300 * _M),
        ("Small ($300M-$2B)", 300 * _M, 2 * _B), ("Mid ($2B-$10B)", 2 * _B, 10 * _B),
        ("Large ($10B-$200B)", 10 * _B, 200 * _B), ("Mega ($200B+)", 200 * _B, None),
        ("Under $2B", None, 2 * _B), ("$1B+", _B, None), ("$10B+", 10 * _B, None),
        ("$100B+", 100 * _B, None),
    ), scale=_M, unit="M$"),
    FilterDef("float_shares", "Float", "Market Cap & Liquidity", "float_shares", ranges=(
        ("Under 10M (low float)", None, 10 * _M), ("Under 50M", None, 50 * _M),
        ("Under 100M", None, 100 * _M), ("Over 100M", 100 * _M, None),
        ("Over 1B", _B, None),
    ), scale=_M, unit="M sh"),
    FilterDef("shares_outstanding", "Shares outstanding", "Market Cap & Liquidity",
              "shares_outstanding", ranges=(
        ("Under 50M", None, 50 * _M), ("Under 100M", None, 100 * _M),
        ("Over 100M", 100 * _M, None), ("Over 1B", _B, None),
    ), scale=_M, unit="M sh"),

    # ---------------- Volatility & risk ----------------
    FilterDef("atr", "ATR (14)", "Volatility & Risk", "atr",
              ranges=_ranges_over_under([0.25, 0.5, 1, 2, 5], "${:g}"), unit="$"),
    FilterDef("atr_pct", "ATR %", "Volatility & Risk", "atr_pct",
              ranges=_ranges_over_under([1, 2, 3, 5, 8], "{:g}%"), unit="%"),
    FilterDef("adr_pct", "Avg daily range %", "Volatility & Risk", "adr_pct",
              ranges=_ranges_over_under([1, 2, 3, 5, 8], "{:g}%"), unit="%"),
    FilterDef("volatility_30d_pct", "Volatility 30d (ann.)", "Volatility & Risk",
              "volatility_30d_pct", ranges=_ranges_over_under([20, 40, 60, 100], "{:g}%"),
              unit="%"),
    FilterDef("volatility_90d_pct", "Volatility 90d (ann.)", "Volatility & Risk",
              "volatility_90d_pct", ranges=_ranges_over_under([20, 40, 60, 100], "{:g}%"),
              unit="%"),
    FilterDef("beta", "Beta (vs SPY)", "Volatility & Risk", "beta", ranges=(
        ("Under 0.5", None, 0.5), ("Under 1", None, 1), ("Over 1", 1, None),
        ("Over 1.5", 1.5, None), ("Over 2", 2, None), ("Negative", None, 0),
    )),
    FilterDef("max_drawdown_pct", "Max drawdown (1y)", "Volatility & Risk",
              "max_drawdown_pct", ranges=(
        ("Better than -20%", -20, None), ("Better than -35%", -35, None),
        ("Worse than -35%", None, -35), ("Worse than -50%", None, -50),
    ), unit="%"),

    # ---------------- Technical ----------------
    FilterDef("rsi14", "RSI (14)", "Technical", "rsi14", ranges=(
        ("Oversold (<30)", None, 30), ("Under 40", None, 40),
        ("30 to 50", 30, 50), ("40 to 60", 40, 60), ("50 to 70", 50, 70),
        ("Over 50", 50, None), ("Over 60", 60, None), ("Overbought (>70)", 70, None),
        ("Extreme oversold (<20)", None, 20), ("Extreme overbought (>80)", 80, None),
    )),
    FilterDef("macd_hist", "MACD histogram", "Technical", "macd_hist", ranges=(
        ("Positive (bullish)", 0, None), ("Negative (bearish)", None, 0),
    )),
    FilterDef("adx14", "ADX (14) trend strength", "Technical", "adx14", ranges=(
        ("Trending (>25)", 25, None), ("Strong trend (>40)", 40, None),
        ("Rangebound (<20)", None, 20),
    )),
    FilterDef("cci20", "CCI (20)", "Technical", "cci20", ranges=(
        ("Over +100", 100, None), ("Under -100", None, -100),
    )),
    FilterDef("willr14", "Williams %R", "Technical", "willr14", ranges=(
        ("Oversold (<-80)", None, -80), ("Overbought (>-20)", -20, None),
    )),
    FilterDef("stoch_k", "Stochastic %K", "Technical", "stoch_k", ranges=(
        ("Oversold (<20)", None, 20), ("Overbought (>80)", 80, None),
    )),
    FilterDef("stoch_d", "Stochastic %D", "Technical", "stoch_d", ranges=(
        ("Oversold (<20)", None, 20), ("Overbought (>80)", 80, None),
    )),
    FilterDef("bb_pos_pct", "Bollinger position", "Technical", "bb_pos_pct", ranges=(
        ("At/below lower band", None, 5), ("Lower half", None, 50),
        ("Upper half", 50, None), ("At/above upper band", 95, None),
    ), unit="%"),
    FilterDef("bb_width_pct", "Bollinger width", "Technical", "bb_width_pct", ranges=(
        ("Squeeze (<4%)", None, 4), ("Tight (<8%)", None, 8),
        ("Wide (>15%)", 15, None), ("Very wide (>25%)", 25, None),
    ), unit="%", description="Band width as % of the middle band — low width "
                             "often precedes a volatility expansion"),
    FilterDef("keltner_pos_pct", "Keltner position", "Technical", "keltner_pos_pct", ranges=(
        ("Below lower channel", None, 0), ("Above upper channel", 100, None),
    ), unit="%"),
    FilterDef("donchian_pos_pct", "Donchian position (20d)", "Technical",
              "donchian_pos_pct", ranges=(
        ("At channel low", None, 5), ("At channel high", 95, None),
    ), unit="%"),
    FilterDef("ichimoku_cloud", "Ichimoku cloud", "Technical", "ichimoku_cloud",
              kind="choice"),
    FilterDef("obv_trend_20d", "OBV trend (20d)", "Technical", "obv_trend_20d", ranges=(
        ("Accumulation (>+20)", 20, None), ("Distribution (<-20)", None, -20),
    ), description="Net OBV change over 20 days as % of 20-day volume"),
    FilterDef("price_vs_vwap20_pct", "Price vs VWAP (20d)", "Technical",
              "price_vs_vwap20_pct", ranges=(
        ("Above VWAP", 0, None), ("Below VWAP", None, 0),
        ("2%+ above", 2, None), ("2%+ below", None, -2),
    ), unit="%"),

    # ---------------- Trend ----------------
    FilterDef("above_ema20", "Price above EMA 20", "Trend", "above_ema20", kind="flag"),
    FilterDef("above_ema50", "Price above EMA 50", "Trend", "above_ema50", kind="flag"),
    FilterDef("above_ema200", "Price above EMA 200", "Trend", "above_ema200", kind="flag"),
    FilterDef("price_vs_ema20_pct", "Distance from EMA 20", "Trend",
              "price_vs_ema20_pct", ranges=(
        ("2%+ above", 2, None), ("5%+ above", 5, None), ("Within ±2%", -2, 2),
        ("2%+ below", None, -2), ("5%+ below", None, -5),
    ), unit="%"),
    FilterDef("price_vs_ema50_pct", "Distance from EMA 50", "Trend",
              "price_vs_ema50_pct", ranges=(
        ("5%+ above", 5, None), ("10%+ above", 10, None), ("Within ±3%", -3, 3),
        ("5%+ below", None, -5), ("10%+ below", None, -10),
    ), unit="%"),
    FilterDef("price_vs_ema200_pct", "Distance from EMA 200", "Trend",
              "price_vs_ema200_pct", ranges=(
        ("10%+ above", 10, None), ("25%+ above", 25, None), ("Within ±5%", -5, 5),
        ("10%+ below", None, -10), ("25%+ below", None, -25),
    ), unit="%"),
    FilterDef("above_sma50", "Price above SMA 50", "Trend", "above_sma50", kind="flag"),
    FilterDef("above_sma200", "Price above SMA 200", "Trend", "above_sma200", kind="flag"),
    FilterDef("ma50_above_ma200", "SMA 50 above SMA 200", "Trend", "ma50_above_ma200",
              kind="flag"),
    FilterDef("golden_cross", "Golden cross (20d)", "Trend", "golden_cross", kind="flag",
              description="SMA50 crossed above SMA200 within the last 20 sessions"),
    FilterDef("death_cross", "Death cross (20d)", "Trend", "death_cross", kind="flag",
              description="SMA50 crossed below SMA200 within the last 20 sessions"),
    FilterDef("from_high_52w_pct", "Distance from 52w high", "Trend",
              "from_high_52w_pct", ranges=(
        ("Within 5%", -5, None), ("Within 10%", -10, None), ("Within 20%", -20, None),
        ("30%+ below", None, -30), ("50%+ below", None, -50),
    ), unit="%"),
    FilterDef("from_low_52w_pct", "Distance from 52w low", "Trend",
              "from_low_52w_pct", ranges=(
        ("Within 10%", None, 10), ("Within 20%", None, 20),
        ("50%+ above", 50, None), ("100%+ above", 100, None),
    ), unit="%"),
    FilterDef("new_high_52w", "New 52-week high", "Trend", "new_high_52w", kind="flag"),
    FilterDef("new_low_52w", "New 52-week low", "Trend", "new_low_52w", kind="flag"),
    FilterDef("sma50_slope_pct", "SMA 50 slope (20d)", "Trend", "sma50_slope_pct", ranges=(
        ("Rising", 0, None), ("Rising 2%+", 2, None), ("Falling", None, 0),
        ("Falling 2%+", None, -2),
    ), unit="%"),

    # ---------------- Momentum ----------------
    FilterDef("ret_1w_pct", "1-week return", "Momentum", "ret_1w_pct",
              ranges=_ranges_over_under([2, 5, 10], "{:g}%", "Up", "Down")[:3] + (
        ("Down 2%+", None, -2), ("Down 5%+", None, -5), ("Down 10%+", None, -10),
    ), unit="%"),
    FilterDef("ret_1m_pct", "1-month return", "Momentum", "ret_1m_pct", ranges=(
        ("Up", 0, None), ("Up 5%+", 5, None), ("Up 10%+", 10, None), ("Up 20%+", 20, None),
        ("Down", None, 0), ("Down 10%+", None, -10), ("Down 20%+", None, -20),
    ), unit="%"),
    FilterDef("ret_3m_pct", "3-month return", "Momentum", "ret_3m_pct", ranges=(
        ("Up", 0, None), ("Up 10%+", 10, None), ("Up 25%+", 25, None), ("Up 50%+", 50, None),
        ("Down", None, 0), ("Down 20%+", None, -20),
    ), unit="%"),
    FilterDef("ret_6m_pct", "6-month return", "Momentum", "ret_6m_pct", ranges=(
        ("Up", 0, None), ("Up 20%+", 20, None), ("Up 50%+", 50, None),
        ("Down", None, 0), ("Down 30%+", None, -30),
    ), unit="%"),
    FilterDef("ret_ytd_pct", "YTD return", "Momentum", "ret_ytd_pct", ranges=(
        ("Up", 0, None), ("Up 20%+", 20, None), ("Up 50%+", 50, None),
        ("Down", None, 0), ("Down 20%+", None, -20),
    ), unit="%"),
    FilterDef("ret_1y_pct", "1-year return", "Momentum", "ret_1y_pct", ranges=(
        ("Up", 0, None), ("Up 25%+", 25, None), ("Up 50%+", 50, None), ("Up 100%+", 100, None),
        ("Down", None, 0), ("Down 30%+", None, -30),
    ), unit="%"),
    FilterDef("rel_strength_3m_pct", "Rel. strength vs SPY (3m)", "Momentum",
              "rel_strength_3m_pct", ranges=(
        ("Outperforming", 0, None), ("Outperforming 10%+", 10, None),
        ("Underperforming", None, 0), ("Underperforming 10%+", None, -10),
    ), unit="%"),
    FilterDef("momentum_10d_pct", "Momentum (10d)", "Momentum", "momentum_10d_pct",
              ranges=(("Positive", 0, None), ("Negative", None, 0)), unit="%"),
    FilterDef("roc_20d_pct", "ROC (20d)", "Momentum", "roc_20d_pct",
              ranges=(("Positive", 0, None), ("Negative", None, 0)), unit="%"),
    FilterDef("breakout_20d", "Breakout (20d channel)", "Momentum", "breakout_20d",
              kind="flag", description="Close above the prior 20-day high"),
    FilterDef("breakdown_20d", "Breakdown (20d channel)", "Momentum", "breakdown_20d",
              kind="flag", description="Close below the prior 20-day low"),

    # ---------------- Company ----------------
    FilterDef("sector", "Sector", "Company", "sector", kind="choice"),
    FilterDef("industry", "Industry", "Company", "industry", kind="choice"),
    FilterDef("country", "Country", "Company", "country", kind="choice"),
    FilterDef("exchange", "Exchange", "Company", "exchange", kind="choice"),
    FilterDef("employees", "Employees", "Company", "employees",
              ranges=_ranges_over_under([100, 1000, 10000, 100000], "{:,.0f}")),
    FilterDef("dividend_yield_pct", "Dividend yield", "Company", "dividend_yield_pct",
              ranges=(
        ("None", None, 0.0001), ("Positive", 0.0001, None), ("Over 2%", 2, None),
        ("Over 4%", 4, None), ("Over 6%", 6, None), ("Over 8%", 8, None),
    ), unit="%"),
    FilterDef("pe", "P/E", "Company", "pe", ranges=(
        ("Under 10", None, 10), ("Under 15", None, 15), ("Under 20", None, 20),
        ("Under 30", None, 30), ("Over 30", 30, None), ("Over 50", 50, None),
        ("Negative (loss)", None, 0),
    )),
    FilterDef("forward_pe", "Forward P/E", "Company", "forward_pe", ranges=(
        ("Under 10", None, 10), ("Under 15", None, 15), ("Under 20", None, 20),
        ("Over 30", 30, None),
    )),
    FilterDef("peg", "PEG", "Company", "peg", ranges=(
        ("Under 1", None, 1), ("Under 2", None, 2), ("Over 2", 2, None),
    )),
    FilterDef("eps", "EPS (ttm)", "Company", "eps", ranges=(
        ("Positive", 0, None), ("Negative", None, 0), ("Over $1", 1, None),
        ("Over $5", 5, None),
    ), unit="$"),
    FilterDef("revenue", "Revenue (ttm)", "Company", "revenue", ranges=(
        ("Over $100M", 100 * _M, None), ("Over $1B", _B, None), ("Over $10B", 10 * _B, None),
        ("Under $100M", None, 100 * _M),
    ), scale=_M, unit="M$"),
    FilterDef("gross_margin_pct", "Gross margin", "Company", "gross_margin_pct",
              ranges=_ranges_over_under([20, 40, 60, 80], "{:g}%"), unit="%"),
    FilterDef("operating_margin_pct", "Operating margin", "Company",
              "operating_margin_pct", ranges=(
        ("Positive", 0, None), ("Over 15%", 15, None), ("Over 30%", 30, None),
        ("Negative", None, 0),
    ), unit="%"),
    FilterDef("profit_margin_pct", "Profit margin", "Company", "profit_margin_pct", ranges=(
        ("Positive", 0, None), ("Over 10%", 10, None), ("Over 20%", 20, None),
        ("Negative", None, 0),
    ), unit="%"),
    FilterDef("debt_to_equity", "Debt / equity", "Company", "debt_to_equity", ranges=(
        ("Under 0.5", None, 50), ("Under 1", None, 100), ("Over 1", 100, None),
        ("Over 2", 200, None),
    ), description="Yahoo reports this as a percent (100 = 1.0x)"),
    FilterDef("current_ratio", "Current ratio", "Company", "current_ratio",
              ranges=(("Over 1", 1, None), ("Over 2", 2, None), ("Under 1", None, 1))),
    FilterDef("quick_ratio", "Quick ratio", "Company", "quick_ratio",
              ranges=(("Over 1", 1, None), ("Under 1", None, 1))),
    FilterDef("book_value", "Book value / share", "Company", "book_value",
              ranges=_ranges_over_under([1, 5, 20], "${:g}"), unit="$"),
    FilterDef("price_to_book", "Price / book", "Company", "price_to_book", ranges=(
        ("Under 1", None, 1), ("Under 3", None, 3), ("Over 3", 3, None), ("Over 10", 10, None),
    )),
    FilterDef("price_to_sales", "Price / sales", "Company", "price_to_sales", ranges=(
        ("Under 1", None, 1), ("Under 3", None, 3), ("Over 5", 5, None), ("Over 10", 10, None),
    )),
    FilterDef("cash", "Total cash", "Company", "cash", ranges=(
        ("Over $100M", 100 * _M, None), ("Over $1B", _B, None), ("Over $10B", 10 * _B, None),
    ), scale=_M, unit="M$"),
    FilterDef("free_cash_flow", "Free cash flow", "Company", "free_cash_flow", ranges=(
        ("Positive", 0, None), ("Negative", None, 0), ("Over $1B", _B, None),
    ), scale=_M, unit="M$"),
    FilterDef("roe_pct", "Return on equity", "Company", "roe_pct", ranges=(
        ("Positive", 0, None), ("Over 15%", 15, None), ("Over 30%", 30, None),
        ("Negative", None, 0),
    ), unit="%"),
    FilterDef("roa_pct", "Return on assets", "Company", "roa_pct", ranges=(
        ("Positive", 0, None), ("Over 10%", 10, None), ("Negative", None, 0),
    ), unit="%"),
    FilterDef("inst_own_pct", "Institutional ownership", "Company", "inst_own_pct",
              ranges=_ranges_over_under([20, 50, 80], "{:g}%"), unit="%"),
    FilterDef("insider_own_pct", "Insider ownership", "Company", "insider_own_pct",
              ranges=_ranges_over_under([5, 10, 30], "{:g}%"), unit="%"),
    FilterDef("short_float_pct", "Short float", "Company", "short_float_pct", ranges=(
        ("Under 5%", None, 5), ("Over 5%", 5, None), ("Over 10%", 10, None),
        ("Over 20% (squeeze)", 20, None), ("Over 30%", 30, None),
    ), unit="%"),

    # ---------------- News & analysts ----------------
    FilterDef("news_count", "News signals (7d)", "News & Analysts", "news_count",
              ranges=(
        ("Any news (1+)", 1, None), ("3+ signals", 3, None), ("5+ signals", 5, None),
        ("10+ signals", 10, None), ("No news", None, 0),
    ), description="News-engine signals recorded for this symbol in the last "
                   "7 days (from your News/Discover scans)"),
    FilterDef("recommendation", "Analyst consensus", "News & Analysts",
              "recommendation", kind="choice",
              description="Yahoo analyst consensus (needs company data)"),

    # Screener-computed composite
    FilterDef("score", "Technical score", "Technical", "score", ranges=(
        ("Over 70 (bullish)", 70, None), ("Over 85", 85, None),
        ("Under 30 (bearish)", None, 30), ("30 to 70 (neutral)", 30, 70),
    )),
    FilterDef("signal", "Signal", "Technical", "signal", kind="choice"),
]

FILTERS_BY_KEY = {f.key: f for f in FILTERS}


def filters_in_category(category: str) -> list[FilterDef]:
    return [f for f in FILTERS if f.category == category]


def available_columns(table: pd.DataFrame) -> set[str]:
    """Columns that exist and hold at least one real value in this snapshot."""
    if table is None or table.empty:
        return set()
    usable = set()
    for column in table.columns:
        series = table[column]
        if series.dtype == object:
            if series.notna().any():
                usable.add(column)
        elif series.notna().sum() > 0:
            usable.add(column)
    return usable


def choice_values(table: pd.DataFrame, column: str) -> list[str]:
    """Distinct values for a categorical filter, sorted, NaN dropped."""
    if table is None or table.empty or column not in table.columns:
        return []
    values = table[column].dropna().unique().tolist()
    return sorted(str(v) for v in values if str(v).strip())


def _range_mask(series: pd.Series, lo, hi) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    mask = values.notna()
    if lo is not None:
        mask &= values >= lo
    if hi is not None:
        mask &= values <= hi
    return mask


def apply_filters(table: pd.DataFrame, active: dict[str, dict]) -> pd.Series:
    """AND-combine every active filter into one boolean mask over `table`.

    `active`: {filter_key: selection-dict} (see module docstring). Unknown
    keys and filters over unavailable columns are skipped rather than raising,
    so stale presets degrade gracefully.
    """
    mask = pd.Series(True, index=table.index)
    if table.empty:
        return mask
    for key, selection in active.items():
        fdef = FILTERS_BY_KEY.get(key)
        if fdef is None or fdef.column not in table.columns or not selection:
            continue
        series = table[fdef.column]
        if not series.notna().any():
            # Column exists but the provider supplied no data (e.g. short
            # float without a richer API): treat the filter as disabled
            # rather than filtering everything out.
            continue
        kind = selection.get("kind")

        if kind == "preset":
            named = {label: (lo, hi) for label, lo, hi in fdef.ranges}
            if selection.get("choice") not in named:
                continue
            lo, hi = named[selection["choice"]]
            mask &= _range_mask(series, lo, hi)
        elif kind == "custom":
            lo, hi = selection.get("min"), selection.get("max")
            if lo is None and hi is None:
                continue
            mask &= _range_mask(series, lo, hi)
        elif kind == "choice":
            values = selection.get("values") or []
            if values:
                mask &= series.astype(str).isin([str(v) for v in values])
        elif kind == "flag":
            want = bool(selection.get("value", True))
            mask &= series.fillna(False).astype(bool) == want
    return mask
