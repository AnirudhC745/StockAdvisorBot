"""Pure evaluator for user-defined (custom) indicators.

A custom indicator is a linear pipeline: an ordered list of step dicts, each
transforming a series into the next. Steps are drawn from a fixed, whitelisted
palette (BLOCKS) — every block maps to a plain pandas/numpy function or reuses
app/screener/indicators.py & app/data.py primitives. There is NO eval/exec and
no arbitrary code: evaluate_pipeline() only dispatches on a known step `type`,
so a saved indicator can't run anything the app didn't ship.

Step shape:
    {"type": <block>, "params": {...}, "input": <ref?>}
`input` (optional) resolves to the series the step transforms:
    - a base series: close/open/high/low/volume/hl2/hlc3/ohlc4
    - "step:N"     : the output of an earlier step (0-based)
    - "builtin:KEY": the primary series of a built-in indicator (e.g. builtin:rsi)
    - omitted      : the previous step's output (or `close` for the first step)

evaluate_pipeline(steps, bars) -> registry.IndicatorRender, so a custom indicator
renders through the exact same path as a built-in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.charts.registry import IndicatorRender, ParamDef, PlotSeries
from app.data import sma as sma_series
from app.screener import indicators as ind
from app.ui import theme

MAX_STEPS = 24

BASE_SERIES = ("close", "open", "high", "low", "volume", "hl2", "hlc3", "ohlc4")


def _base_series(bars: pd.DataFrame, name: str) -> pd.Series:
    o, h, l, c, v = bars["Open"], bars["High"], bars["Low"], bars["Close"], bars["Volume"]
    table = {
        "close": c, "open": o, "high": h, "low": l, "volume": v,
        "hl2": (h + l) / 2, "hlc3": (h + l + c) / 3, "ohlc4": (o + h + l + c) / 4,
    }
    if name not in table:
        raise ValueError(f"unknown base series '{name}'")
    return table[name]


class _Ctx:
    def __init__(self, bars: pd.DataFrame):
        self.bars = bars
        self.outputs: list[pd.Series] = []

    def resolve(self, ref: str) -> pd.Series:
        if ref in BASE_SERIES:
            return _base_series(self.bars, ref)
        if ref.startswith("step:"):
            i = int(ref.split(":", 1)[1])
            if not (0 <= i < len(self.outputs)):
                raise ValueError(f"step ref out of range: {ref}")
            return self.outputs[i]
        if ref.startswith("builtin:"):
            key = ref.split(":", 1)[1]
            from app.charts import registry as reg   # lazy: avoid import cycle
            spec = reg.get_indicator(key)
            if spec is None:
                raise ValueError(f"unknown builtin '{key}'")
            render = spec.compute(self.bars, spec.default_params())
            return pd.Series(render.series[0].values, index=self.bars.index)
        raise ValueError(f"unknown input ref '{ref}'")


def _operand(params: dict, ctx: _Ctx):
    """A math/crossover operand: either a constant or another series ref."""
    op = params.get("operand") or {}
    if op.get("kind") == "const":
        return float(op.get("value", 0.0))
    return ctx.resolve(str(op.get("value", "close")))


# --------------------------------------------------------------------------
# Step functions (all pure; degrade to NaN, never raise on short input)
# --------------------------------------------------------------------------

def _f_sma(inp, p, ctx):
    return sma_series(inp, max(1, int(p.get("period", 20))))


def _f_ema(inp, p, ctx):
    return ind.ema(inp, max(1, int(p.get("period", 20))))


def _f_wma(inp, p, ctx):
    w = max(1, int(p.get("period", 20)))
    weights = np.arange(1, w + 1, dtype=float)
    return inp.rolling(w).apply(lambda a: float(np.dot(a, weights) / weights.sum()), raw=True)


def _f_shift(inp, p, ctx):
    return inp.shift(int(p.get("periods", 1)))


def _f_rolling_min(inp, p, ctx):
    return inp.rolling(max(1, int(p.get("period", 20)))).min()


def _f_rolling_max(inp, p, ctx):
    return inp.rolling(max(1, int(p.get("period", 20)))).max()


def _f_rolling_std(inp, p, ctx):
    return inp.rolling(max(2, int(p.get("period", 20)))).std()


def _f_rolling_sum(inp, p, ctx):
    return inp.rolling(max(1, int(p.get("period", 20)))).sum()


def _f_roc(inp, p, ctx):
    k = max(1, int(p.get("period", 10)))
    return (inp / inp.shift(k) - 1.0) * 100.0


def _f_math(inp, p, ctx):
    rhs = _operand(p, ctx)
    op = p.get("op", "+")
    if op == "+":
        return inp + rhs
    if op == "-":
        return inp - rhs
    if op == "*":
        return inp * rhs
    if op == "/":
        if isinstance(rhs, pd.Series):
            return inp / rhs.replace(0, np.nan)
        return inp / (np.nan if rhs == 0 else rhs)
    raise ValueError(f"unknown math op '{op}'")


def _f_clamp(inp, p, ctx):
    lo = p.get("min")
    hi = p.get("max")
    return inp.clip(lower=lo if lo is not None else None,
                    upper=hi if hi is not None else None)


def _f_abs(inp, p, ctx):
    return inp.abs()


def _f_normalize(inp, p, ctx):
    w = max(2, int(p.get("period", 20)))
    lo = inp.rolling(w).min()
    hi = inp.rolling(w).max()
    return (inp - lo) / (hi - lo).replace(0, np.nan) * 100.0


def _f_threshold(inp, p, ctx):
    val = float(p.get("value", 0.0))
    op = p.get("op", ">")
    cond = {">": inp > val, "<": inp < val, ">=": inp >= val, "<=": inp <= val}.get(op)
    if cond is None:
        raise ValueError(f"unknown threshold op '{op}'")
    return inp.where(cond)                 # input value where true, else NaN (markers)


def _cross(inp, ctx, params, up: bool):
    rhs = _operand(params, ctx)
    rhs_s = rhs if isinstance(rhs, pd.Series) else pd.Series(rhs, index=inp.index)
    prev = inp.shift(1) - rhs_s.shift(1)
    cur = inp - rhs_s
    cond = (prev <= 0) & (cur > 0) if up else (prev >= 0) & (cur < 0)
    return inp.where(cond)


def _f_crossover(inp, p, ctx):
    return _cross(inp, ctx, p, up=True)


def _f_crossunder(inp, p, ctx):
    return _cross(inp, ctx, p, up=False)


STEP_FUNCS = {
    "sma": _f_sma, "ema": _f_ema, "wma": _f_wma, "shift": _f_shift,
    "rolling_min": _f_rolling_min, "rolling_max": _f_rolling_max,
    "rolling_std": _f_rolling_std, "rolling_sum": _f_rolling_sum,
    "roc": _f_roc, "math": _f_math, "clamp": _f_clamp, "abs": _f_abs,
    "normalize": _f_normalize, "threshold": _f_threshold,
    "crossover": _f_crossover, "crossunder": _f_crossunder,
}

_MARKER_STEPS = {"threshold", "crossover", "crossunder"}


# --------------------------------------------------------------------------
# Block palette metadata (drives the builder dialog's forms)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockDef:
    type: str
    label: str
    category: str
    params: tuple = ()          # tuple[ParamDef]
    has_operand: bool = False   # a ref-or-const second operand (math / crossovers)
    has_op: tuple = ()          # choices for an "op" dropdown, if any


def _P(name, label, default, lo=1, hi=100000, is_int=True):
    return ParamDef(name, label, default, lo, hi, is_int)


BLOCKS: tuple[BlockDef, ...] = (
    BlockDef("sma", "Moving average (SMA)", "Smooth", (_P("period", "Period", 20),)),
    BlockDef("ema", "Moving average (EMA)", "Smooth", (_P("period", "Period", 20),)),
    BlockDef("wma", "Moving average (WMA)", "Smooth", (_P("period", "Period", 20),)),
    BlockDef("shift", "Shift / offset", "Transform", (_P("periods", "Bars", 1, -1000, 1000),)),
    BlockDef("roc", "Rate of change %", "Transform", (_P("period", "Period", 10),)),
    BlockDef("normalize", "Normalize 0–100", "Transform", (_P("period", "Window", 20),)),
    BlockDef("abs", "Absolute value", "Transform"),
    BlockDef("clamp", "Clamp", "Transform",
             (_P("min", "Min", 0, -1e9, 1e9, is_int=False),
              _P("max", "Max", 100, -1e9, 1e9, is_int=False))),
    BlockDef("rolling_min", "Rolling min", "Rolling", (_P("period", "Period", 20),)),
    BlockDef("rolling_max", "Rolling max", "Rolling", (_P("period", "Period", 20),)),
    BlockDef("rolling_std", "Rolling std dev", "Rolling", (_P("period", "Period", 20),)),
    BlockDef("rolling_sum", "Rolling sum", "Rolling", (_P("period", "Period", 20),)),
    BlockDef("math", "Combine (±×÷)", "Combine", has_operand=True,
             has_op=("+", "-", "*", "/")),
    BlockDef("threshold", "Threshold marker", "Signal",
             (_P("value", "Level", 0, -1e9, 1e9, is_int=False),), has_op=(">", "<", ">=", "<=")),
    BlockDef("crossover", "Crosses above", "Signal", has_operand=True),
    BlockDef("crossunder", "Crosses below", "Signal", has_operand=True),
)

BLOCKS_BY_TYPE = {b.type: b for b in BLOCKS}


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def _resolve_input(step: dict, ctx: _Ctx, index: int) -> pd.Series:
    ref = step.get("input")
    if ref:
        return ctx.resolve(ref)
    if index == 0:
        return _base_series(ctx.bars, "close")
    return ctx.outputs[-1]


def evaluate_pipeline(steps, bars: pd.DataFrame, pane: str = "own",
                      name: str = "Custom", color: str | None = None) -> IndicatorRender:
    """Run the step pipeline over `bars` and wrap the final series as an
    IndicatorRender. Raises ValueError on a malformed pipeline (unknown block,
    dangling ref) — callers catch and skip so one bad custom indicator can't
    break the chart."""
    color = color or theme.INDICATOR_COLORS["custom"]
    n = len(bars)
    if not steps:
        return IndicatorRender(pane, [PlotSeries(name, np.full(n, np.nan), "line", color)])
    if len(steps) > MAX_STEPS:
        raise ValueError(f"pipeline too long ({len(steps)} > {MAX_STEPS})")

    ctx = _Ctx(bars)
    last_style = "line"
    for i, step in enumerate(steps):
        step_type = step.get("type")
        fn = STEP_FUNCS.get(step_type)
        if fn is None:
            raise ValueError(f"unknown step type '{step_type}'")
        inp = _resolve_input(step, ctx, i)
        out = fn(inp, step.get("params") or {}, ctx)
        if not isinstance(out, pd.Series):
            out = pd.Series(out, index=bars.index)
        ctx.outputs.append(out)
        last_style = "marker" if step_type in _MARKER_STEPS else "line"

    final = np.asarray(ctx.outputs[-1], dtype=float)
    return IndicatorRender(pane, [PlotSeries(name, final, last_style, color)])
