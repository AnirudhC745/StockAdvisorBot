"""Orchestrates one backtest: fetch cached data, build signals, run the engine.

This is the single entry point the UI worker and the optimizer both use, so
data fetching/caching and the "which strategies actually have data" rules
live in exactly one place.
"""

import datetime
import logging

from app.strategies import ANALYST

from app.backtest import data as bt_data
from app.backtest.config import INTEL, NEWS, BacktestConfig
from app.backtest.engine import BacktestResult, run_backtest
from app.backtest.signals import build_symbol_signals

log = logging.getLogger(__name__)


def news_settings(cfg: BacktestConfig) -> dict:
    """Settings dict for the news pipeline: always the deterministic
    rule-based backend — a backtest can't wait on (or vary with) an LLM."""
    return {
        "news_backend": "rule_based",
        "news_min_importance": cfg.news_min_importance,
        "news_min_confidence": cfg.news_min_confidence,
        "news_relevance_min_score": 60,
    }


def prepare_data(cfg: BacktestConfig, api_key: str = "", status=None):
    """Fetch (or reuse cached) bars, benchmark, and news for a config.

    Returns (bars: {symbol: df}, bench_df|None, news: {symbol: {date: verdict}},
    report: DataReport). Pure data — no strategy parameters involved — so one
    prepare feeds an entire optimization grid.
    """
    wanted = set(cfg.buy_strategies) | set(cfg.sell_strategies)
    report = bt_data.DataReport(
        news_requested=NEWS in wanted,
        analyst_requested=ANALYST in wanted,
    )

    bars: dict = {}
    for sym in cfg.symbols:
        if status:
            status(f"Loading price history · {sym}")
        df = bt_data.fetch_bars(sym, cfg.years)
        if df is None or len(df) < 30:
            report.missing_symbols.append(sym)
        else:
            bars[sym] = df
    report.symbols = sorted(bars)
    if not bars:
        report.build_warnings(datetime.date.today())
        return bars, None, {}, report

    start = min(df.index[0] for df in bars.values()).date()
    end = max(df.index[-1] for df in bars.values()).date()
    report.start, report.end = start.isoformat(), end.isoformat()

    bench = None
    if cfg.benchmark:
        if status:
            status(f"Loading benchmark · {cfg.benchmark}")
        bench = bt_data.fetch_bars(cfg.benchmark, cfg.years)

    news: dict = {}
    if report.news_requested:
        if not api_key:
            report.warnings.append(
                "News strategy enabled but no Finnhub API key is configured — "
                "news signals skipped."
            )
        else:
            settings = news_settings(cfg)
            for sym in sorted(bars):
                if status:
                    status(f"Replaying news archive · {sym}")
                day_signals, coverage = bt_data.fetch_news_signals(
                    sym, api_key, start, end, settings
                )
                news[sym] = day_signals
                report.news_coverage[sym] = coverage

    report.build_warnings(start)
    return bars, bench, news, report


def run(
    cfg: BacktestConfig,
    api_key: str = "",
    progress=None,
    should_stop=None,
    status=None,
    prepared=None,          # reuse (bars, bench, news, report) from prepare_data
    record_replay: bool = True,
    date_start=None,
    date_end=None,
) -> BacktestResult:
    bars, bench, news, report = prepared or prepare_data(cfg, api_key, status)
    if not bars:
        raise ValueError(
            "No usable price history. " + " ".join(report.warnings)
        )

    # Intel score-threshold strategy (M15): real PIT score history only —
    # reconstruction is opt-in offline tooling (see backtest.intel_scores).
    intel_scores: dict = {}
    if INTEL in set(cfg.buy_strategies) | set(cfg.sell_strategies):
        try:
            from app.backtest.intel_scores import pit_score_history
            from app.intel.data.pit import PointInTimeStore
            from app.storage import APP_SUPPORT_DIR
            intel_scores = pit_score_history(
                PointInTimeStore(APP_SUPPORT_DIR / "intel"), bars.keys())
        except Exception:  # noqa: BLE001 — missing history is a warning, not a crash
            log.exception("intel score history unavailable")
        if not intel_scores:
            report.warnings.append(
                "Intel strategy enabled but no PIT score history exists yet — "
                "intel signals never fire. Run intel sweeps to accrue history."
            )

    if status:
        status("Computing signals…")
    signals = {
        sym: build_symbol_signals(sym, df, cfg, news.get(sym),
                                  intel_scores.get(sym))
        for sym, df in bars.items()
    }
    if status:
        status("Simulating…")
    result = run_backtest(
        cfg, signals, bench, progress=progress, should_stop=should_stop,
        record_replay=record_replay, date_start=date_start, date_end=date_end,
    )
    result.warnings = list(report.warnings)
    return result
