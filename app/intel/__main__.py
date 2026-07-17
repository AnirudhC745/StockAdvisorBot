"""Headless intel CLI (Milestone 18) — the platform without the app.

    python -m app.intel sweep  [--limit N] [--symbols A,B] [--offline]
                               [--bars-root P] [--pit-root P] [--notify]
    python -m app.intel score  [SYMBOL ...] [--top 20] [--pit-root P]
    python -m app.intel report [--top 10] [--pit-root P] [--bars-root P]
                               [--notify]

`sweep` scores the cached universe and appends to the point-in-time store
(the same code path as the in-app worker, minus Qt). `score` prints the
latest persisted scores. `report` is the morning digest: top names, the
day's movers, and the paper book's fresh edge-triggered proposals.

Everything imports lazily inside the command functions so this module
stays inert under the layer-purity gate (app.intel never imports Qt).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _default_roots():
    from app.storage import APP_SUPPORT_DIR
    return (APP_SUPPORT_DIR / "screener" / "bars",
            APP_SUPPORT_DIR / "intel")


def _load_bars(bars_root: Path, symbols: list[str] | None,
               limit: int) -> tuple[dict, "object"]:
    """(bars, benchmark close) from the shared shard store."""
    from app.intel.data.bars import BarStore

    store = BarStore(root=bars_root)
    wanted = {s.upper() for s in symbols} if symbols else None
    bars: dict = {}
    bench = None
    for sid in range(store.shard_count):
        shard = store.load_shard(sid)
        for symbol, frame in shard["bars"].items():
            if frame is None or frame.empty:
                continue
            if symbol == "SPY":
                bench = frame["Close"]
            if wanted is not None and symbol not in wanted:
                continue
            bars[symbol] = frame
    if wanted is None:
        bars.pop("SPY", None)          # the benchmark isn't a candidate
        if limit and len(bars) > limit:
            bars = dict(sorted(bars.items())[:limit])
    return bars, bench


def _notify(title: str, message: str) -> None:
    """macOS notification via osascript; silently a no-op elsewhere."""
    if sys.platform != "darwin":
        print(f"[notify] {title}: {message}")
        return
    script = ('display notification "{}" with title "{}"'
              .format(message.replace('"', "'")[:200],
                      title.replace('"', "'")))
    try:
        subprocess.run(["osascript", "-e", script], check=False,
                       capture_output=True, timeout=10)
    except OSError:
        pass


# --------------------------------------------------------------------------
# sweep
# --------------------------------------------------------------------------

def cmd_sweep(args) -> int:
    import pandas as pd

    from app.intel.core.config import load_config
    from app.intel.data.pit import PointInTimeStore
    from app.intel.orchestration.sweep import UniverseSweep
    from app.storage import load_state

    bars, bench = _load_bars(args.bars_root, args.symbols, args.limit)
    if not bars:
        print("No cached bars — run a universe scan (or pass --bars-root).")
        return 1

    state = load_state()

    # Free payloads (no network): scan-history news, cached profiles.
    from app.intel.features.fundamentals import profiles_payload
    from app.intel.features.news import signals_from_history
    from app.screener import store as screener_store
    profiles = screener_store.load_profiles()
    news_payload = signals_from_history(state, pd.Timestamp.now())
    fundamentals_payload = profiles_payload(profiles, list(bars))
    sectors = {s: (profiles.get(s) or {}).get("sector") for s in bars}

    earnings_payload = insider_payload = options_payload = None
    etf_payload = None
    if not args.offline:
        from app.intel.core.types import Capability
        from app.intel.data.cache import TTLCache
        from app.intel.data.providers.budget import RateBudget
        from app.intel.data.providers.finnhub_provider import FinnhubProvider
        from app.intel.features.earnings import fetch_earnings_payload
        from app.intel.features.insider import fetch_insider_payload
        from app.intel.features.macro import fetch_sector_etf_payload
        from app.intel.features.options import fetch_options_payload
        from app.screener.providers import get_provider
        from app.storage import watchlist_symbols

        cache = TTLCache(root=args.pit_root / "raw-cache")
        plan = [s for s in watchlist_symbols(state) if s in bars]
        earnings_payload, _ = fetch_earnings_payload(
            plan, get_provider(), cache=cache,
            budget=RateBudget(calls_per_minute=30))
        options_payload, _ = fetch_options_payload(
            plan, get_provider(), cache=cache,
            budget=RateBudget(calls_per_minute=30))
        finnhub = FinnhubProvider(api_key=state.get("finnhub_api_key", ""))
        if Capability.INSIDER in finnhub.capabilities():
            insider_payload, _ = fetch_insider_payload(
                plan, finnhub, cache=cache,
                budget=RateBudget(calls_per_minute=30))
        etf_payload = fetch_sector_etf_payload(get_provider(), cache=cache)

    ml_model = None
    try:
        from app.intel.scoring.ml.model import load_model
        ml_model = load_model(args.pit_root)
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"warning: meta-model artifact failed to load: {exc}")

    sweep = UniverseSweep(load_config(),
                          pit=PointInTimeStore(args.pit_root),
                          ml_model=ml_model)
    _features, cards, report = sweep.run(
        bars, benchmark_close=bench, sector_by_symbol=sectors,
        news_signals=news_payload, fundamentals=fundamentals_payload,
        earnings=earnings_payload, insider=insider_payload,
        options=options_payload, sector_etf_close=etf_payload)

    print(report.summary())
    if args.notify:
        top = max(cards, key=lambda c: c.total) if cards else None
        _notify("Stonks intel sweep",
                f"{report.symbols_ok} symbols in {report.duration_s:.0f}s"
                + (f" · top {top.symbol} {top.total:.0f}" if top else ""))
    return 0


# --------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------

def cmd_score(args) -> int:
    from app.intel.data.pit import PointInTimeStore

    pit = PointInTimeStore(args.pit_root)
    days = pit.dates("scores")
    if not days:
        print("No persisted scores yet — run `python -m app.intel sweep`.")
        return 1
    frame = pit.as_of("scores", days[-1], key="composite")
    if frame is None or frame.empty:
        print("Latest partition has no composite scores.")
        return 1
    if args.symbols:
        wanted = [s.upper() for s in args.symbols]
        frame = frame.loc[[s for s in wanted if s in frame.index]]
    view = frame.sort_values("intel_score", ascending=False)
    if not args.symbols:
        view = view.head(args.top)
    print(f"scores as of {days[-1].isoformat()}:")
    pillar_cols = [c for c in view.columns if c.startswith("pts_")]
    for symbol, row in view.iterrows():
        pillars = " ".join(f"{c[4:]}{row[c]:+.1f}" for c in pillar_cols
                           if row[c] == row[c] and abs(row[c]) >= 0.05)
        print(f"  {symbol:6s} {row['intel_score']:5.1f}  {pillars}")
    return 0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def cmd_report(args) -> int:
    from app.intel.data.pit import PointInTimeStore

    pit = PointInTimeStore(args.pit_root)
    days = pit.dates("scores")
    if not days:
        print("No persisted scores yet — run `python -m app.intel sweep`.")
        return 1
    today = pit.as_of("scores", days[-1], key="composite")
    if today is None or today.empty:
        print("Latest partition has no composite scores.")
        return 1

    lines = [f"# Intel daily report — {days[-1].isoformat()}", ""]
    top = today.sort_values("intel_score", ascending=False).head(args.top)
    lines.append(f"Top {len(top)} by composite score:")
    for symbol, row in top.iterrows():
        lines.append(f"  {symbol:6s} {row['intel_score']:5.1f}")

    if len(days) >= 2:
        previous = pit.as_of("scores", days[-2], key="composite")
        if previous is not None and not previous.empty:
            delta = (today["intel_score"] - previous["intel_score"]).dropna()
            movers = delta.reindex(delta.abs()
                                   .sort_values(ascending=False).index)
            lines.append("")
            lines.append(f"Biggest movers vs {days[-2].isoformat()}:")
            for symbol, change in movers.head(args.top).items():
                lines.append(f"  {symbol:6s} {change:+5.1f} "
                             f"-> {today.loc[symbol, 'intel_score']:.1f}")

    # Paper-book proposals (edge-triggered: quiet unless something is NEW).
    fresh = []
    try:
        from app.intel.core.config import load_config
        from app.intel.decision.portfolio import (
            PaperPortfolioStore,
            new_proposals,
            propose_rebalance,
        )
        bars, _bench = _load_bars(args.bars_root, list(today.index), 0)
        if bars:
            store = PaperPortfolioStore(args.pit_root)
            state = store.load()
            scores = today["intel_score"].to_dict()
            proposals = propose_rebalance(load_config(), state, scores, bars,
                                          as_of=days[-1].isoformat())
            fresh = new_proposals(store, state, proposals,
                                  days[-1].isoformat())
            if fresh:
                lines.append("")
                lines.append("New paper-book proposals:")
                for proposal in fresh:
                    lines.append("  " + proposal.explain()
                                 .replace("\n", "\n  "))
    except Exception as exc:  # noqa: BLE001 — the digest still prints
        lines.append(f"\n(paper proposals unavailable: {exc})")

    digest = "\n".join(lines)
    print(digest)
    if args.notify:
        headline = (f"{len(fresh)} new proposal"
                    f"{'s' if len(fresh) != 1 else ''} · top "
                    f"{top.index[0]} {top.iloc[0]['intel_score']:.0f}"
                    if len(top) else "no scores")
        _notify("Stonks intel report", headline)
    return 0


# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    bars_default, pit_default = _default_roots()
    parser = argparse.ArgumentParser(
        prog="python -m app.intel",
        description="Headless market-intelligence platform CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sweep = sub.add_parser("sweep", help="score the cached universe -> PIT")
    p_sweep.add_argument("--symbols", type=lambda v: v.split(","), default=None)
    p_sweep.add_argument("--limit", type=int, default=0,
                         help="cap the universe size (0 = all cached)")
    p_sweep.add_argument("--offline", action="store_true",
                         help="skip every network payload (cached data only)")
    p_sweep.add_argument("--notify", action="store_true")
    p_sweep.set_defaults(fn=cmd_sweep)

    p_score = sub.add_parser("score", help="print the latest persisted scores")
    p_score.add_argument("symbols", nargs="*", default=[])
    p_score.add_argument("--top", type=int, default=20)
    p_score.set_defaults(fn=cmd_score)

    p_report = sub.add_parser("report", help="morning digest + paper proposals")
    p_report.add_argument("--top", type=int, default=10)
    p_report.add_argument("--notify", action="store_true")
    p_report.set_defaults(fn=cmd_report)

    for p in (p_sweep, p_score, p_report):
        p.add_argument("--bars-root", type=Path, default=bars_default)
        p.add_argument("--pit-root", type=Path, default=pit_default)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
