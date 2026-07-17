"""Sweep profiling harness (Milestone 17).

    ./venv/bin/python -m tools.profile_sweep [--symbols 1000] [--bars 560]
        [--engine technical] [--top 25] [--cprofile]

Builds the SAME synthetic universe as the perf gate (seeded, deterministic),
runs a full sweep (or one engine), and prints the SweepReport timings plus,
with --cprofile, the top functions by cumulative time. Offline tooling —
never imported by the app.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np
import pandas as pd


def synthetic_universe(n_symbols: int, n_bars: int):
    rng = np.random.default_rng(8)
    idx = pd.date_range(end="2026-07-10", periods=n_bars, freq="B", name="Date")
    bars, sectors = {}, {}
    for i in range(n_symbols):
        close = np.maximum(100 + rng.normal(0, 1, n_bars).cumsum(), 1.0)
        spread = np.abs(rng.normal(0, 0.5, n_bars)) + 0.1
        symbol = f"S{i:04d}"
        bars[symbol] = pd.DataFrame(
            {"Open": close - 0.1, "High": close + spread, "Low": close - spread,
             "Close": close, "Volume": 1e6 + rng.integers(0, 5e5, n_bars)},
            index=idx)
        sectors[symbol] = f"Sector{i % 11}"
    bench = pd.Series(400 + rng.normal(0, 2, n_bars).cumsum(), index=idx)
    return bars, sectors, bench


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=1000)
    parser.add_argument("--bars", type=int, default=560)
    parser.add_argument("--engine", type=str, default="",
                        help="profile ONE engine instead of the full sweep")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--cprofile", action="store_true")
    args = parser.parse_args()

    from app.intel.core.config import load_config
    from app.intel.features import builtin  # noqa: F401
    from app.intel.features.base import SweepContext
    from app.intel.features.registry import engine_registry
    from app.intel.orchestration.sweep import UniverseSweep

    bars, sectors, bench = synthetic_universe(args.symbols, args.bars)
    as_of = pd.Timestamp("2026-07-10")

    def run_once():
        if args.engine:
            engine = engine_registry.get(args.engine)
            ctx = SweepContext(as_of=as_of, benchmark_close=bench,
                               sector_by_symbol=sectors)
            t0 = time.perf_counter()
            frame = engine.compute(ctx, bars)
            print(f"{args.engine}: {time.perf_counter() - t0:.2f}s "
                  f"({len(frame.df)} rows, memo {getattr(engine, 'cache_info', {})})")
        else:
            sweep = UniverseSweep(load_config(path=None))
            t0 = time.perf_counter()
            _features, cards, report = sweep.run(
                bars, benchmark_close=bench, sector_by_symbol=sectors,
                as_of=as_of)
            wall = time.perf_counter() - t0
            print(f"TOTAL {wall:.2f}s for {len(cards)} symbols")
            engine_total = sum(report.engine_timings.values())
            for key, seconds in sorted(report.engine_timings.items(),
                                       key=lambda kv: -kv[1]):
                print(f"  {key:12s} {seconds:6.2f}s")
            print(f"  {'(engines)':12s} {engine_total:6.2f}s · "
                  f"scoring+join+overhead {wall - engine_total:.2f}s")

    if args.cprofile:
        profiler = cProfile.Profile()
        profiler.enable()
        run_once()
        profiler.disable()
        stats = pstats.Stats(profiler)
        stats.sort_stats("cumulative").print_stats(args.top)
    else:
        run_once()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
