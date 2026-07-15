"""Indicator registry: one data model for built-in AND custom indicators.

Every indicator is an `IndicatorSpec` whose `compute(bars, params)` returns an
`IndicatorRender` (a list of `PlotSeries` destined either for the price pane as
an overlay, or for their own oscillator sub-pane). The chart widget consumes
only `IndicatorRender` — it never knows or cares whether the numbers came from a
built-in adapter over app/screener/indicators.py or, later, a user-defined
pipeline. That indistinguishability is the whole point: add the render path once
and both built-ins (Phase 1) and custom indicators (Phase 2) light up.

The public API mirrors app/screener/presets.py:
    builtin_indicators()          -> {key: IndicatorSpec}
    user_indicators(state=None)   -> {key: IndicatorSpec}   (custom; empty until Phase 2)
    all_indicators(state=None)    -> merged
    is_builtin(key)               -> bool
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from app.data import rsi as rsi_series
from app.data import sma as sma_series
from app.screener import indicators as ind
from app.ui import theme

# Panel section order.
CATEGORY_ORDER = ["Overlay", "Momentum", "Trend", "Volatility", "Volume", "Custom"]


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PlotSeries:
    name: str                      # legend text, e.g. "EMA 21", "MACD"
    values: np.ndarray             # float array aligned to the bars index (NaN = gap)
    style: str = "line"            # "line" | "histogram" | "band_edge" | "marker"
    color: str = theme.TEXT
    width: float = 1.5
    fill_to: str | None = None     # name of a sibling series to shade between (bands)


@dataclass(frozen=True)
class IndicatorRender:
    pane: str                              # "price" (overlay) | "own" (its own sub-pane)
    series: list[PlotSeries]
    ref_levels: tuple[tuple[float, str], ...] = ()   # e.g. ((30,"30"),(70,"70"))
    y_range: tuple[float, float] | None = None       # fixed axis range, else autoscale


@dataclass(frozen=True)
class ParamDef:
    name: str                      # key in the params dict
    label: str
    default: float
    minimum: float = 1
    maximum: float = 1000
    is_int: bool = True


@dataclass(frozen=True)
class IndicatorSpec:
    key: str                       # stable id + persistence key
    label: str                     # generic UI label, e.g. "EMA"
    category: str                  # one of CATEGORY_ORDER
    compute: Callable[[pd.DataFrame, dict], IndicatorRender]
    params: tuple[ParamDef, ...] = ()
    warmup_bars: int = 0           # extra history needed for a correct value
    builtin: bool = True

    def default_params(self) -> dict:
        return {p.name: (int(p.default) if p.is_int else float(p.default))
                for p in self.params}

    def instance_label(self, params: dict) -> str:
        """Human label for one configured instance, e.g. 'EMA 21'."""
        vals = [params.get(p.name, p.default) for p in self.params]
        if not vals:
            return self.label
        pretty = ",".join(f"{int(v)}" if float(v).is_integer() else f"{v:g}"
                          for v in vals)
        return f"{self.label} {pretty}"


def _arr(series) -> np.ndarray:
    return np.asarray(series, dtype=float)


def _color(params: dict, fallback_key: str) -> str:
    """An instance may carry an assigned color (so several EMAs differ);
    otherwise fall back to the indicator's canonical hue."""
    return params.get("color") or theme.INDICATOR_COLORS.get(fallback_key, theme.TEXT)


# --------------------------------------------------------------------------
# Built-in compute adapters (thin wrappers over the vetted indicator engine)
# --------------------------------------------------------------------------

def _c_sma(bars, params):
    p = int(params.get("period", 50))
    s = sma_series(bars["Close"], p)
    return IndicatorRender("price", [PlotSeries(f"SMA {p}", _arr(s), "line", _color(params, "sma"))])


def _c_ema(bars, params):
    p = int(params.get("period", 21))
    s = ind.ema(bars["Close"], p)
    return IndicatorRender("price", [PlotSeries(f"EMA {p}", _arr(s), "line", _color(params, "ema"))])


def _c_wma(bars, params):
    p = int(params.get("period", 20))
    weights = np.arange(1, p + 1, dtype=float)
    s = bars["Close"].rolling(p).apply(
        lambda w: float(np.dot(w, weights) / weights.sum()), raw=True)
    return IndicatorRender("price", [PlotSeries(f"WMA {p}", _arr(s), "line", _color(params, "wma"))])


def _c_vwap(bars, params):
    p = int(params.get("period", 20))
    s = ind.rolling_vwap(bars, p)
    return IndicatorRender("price", [PlotSeries(f"VWAP {p}", _arr(s), "line", _color(params, "vwap"))])


def _c_bollinger(bars, params):
    w = int(params.get("period", 20))
    n = float(params.get("num_std", 2.0))
    upper, mid, lower = ind.bollinger(bars["Close"], w, n)
    c = theme.INDICATOR_COLORS["bollinger"]
    return IndicatorRender("price", [
        PlotSeries("BB Upper", _arr(upper), "band_edge", c, 1.0, fill_to="BB Lower"),
        PlotSeries("BB Lower", _arr(lower), "band_edge", c, 1.0),
        PlotSeries(f"BB {w},{n:g}", _arr(mid), "line", c, 1.2),
    ])


def _c_keltner(bars, params):
    w = int(params.get("period", 20))
    m = float(params.get("mult", 2.0))
    upper, mid, lower = ind.keltner(bars, w, m)
    c = theme.INDICATOR_COLORS["keltner"]
    return IndicatorRender("price", [
        PlotSeries("KC Upper", _arr(upper), "band_edge", c, 1.0, fill_to="KC Lower"),
        PlotSeries("KC Lower", _arr(lower), "band_edge", c, 1.0),
        PlotSeries(f"KC {w}", _arr(mid), "line", c, 1.2),
    ])


def _c_donchian(bars, params):
    w = int(params.get("period", 20))
    high, low = ind.donchian(bars, w)
    c = theme.INDICATOR_COLORS["donchian"]
    return IndicatorRender("price", [
        PlotSeries(f"Donchian High {w}", _arr(high), "band_edge", c, 1.0, fill_to=f"Donchian Low {w}"),
        PlotSeries(f"Donchian Low {w}", _arr(low), "band_edge", c, 1.0),
    ])


def _c_ichimoku(bars, params):
    tenkan, kijun, senkou_a, senkou_b = ind.ichimoku(bars)
    return IndicatorRender("price", [
        PlotSeries("Senkou A", _arr(senkou_a), "band_edge",
                   theme.INDICATOR_COLORS["ichimoku_cloud"], 0.8, fill_to="Senkou B"),
        PlotSeries("Senkou B", _arr(senkou_b), "band_edge",
                   theme.INDICATOR_COLORS["ichimoku_cloud"], 0.8),
        PlotSeries("Tenkan", _arr(tenkan), "line", theme.INDICATOR_COLORS["ichimoku_tenkan"], 1.2),
        PlotSeries("Kijun", _arr(kijun), "line", theme.INDICATOR_COLORS["ichimoku_kijun"], 1.2),
    ])


def _c_rsi(bars, params):
    p = int(params.get("period", 14))
    s = rsi_series(bars["Close"], p)
    return IndicatorRender(
        "own", [PlotSeries(f"RSI {p}", _arr(s), "line", theme.INDICATOR_COLORS["rsi"])],
        ref_levels=((30, "30"), (70, "70")), y_range=(0, 100))


def _c_macd(bars, params):
    fast = int(params.get("fast", 12))
    slow = int(params.get("slow", 26))
    signal = int(params.get("signal", 9))
    line, sig, hist = ind.macd(bars["Close"], fast, slow, signal)
    return IndicatorRender("own", [
        PlotSeries("Histogram", _arr(hist), "histogram", theme.INDICATOR_COLORS["macd_hist"]),
        PlotSeries(f"MACD {fast},{slow}", _arr(line), "line", theme.INDICATOR_COLORS["macd"]),
        PlotSeries(f"Signal {signal}", _arr(sig), "line", theme.INDICATOR_COLORS["macd_signal"]),
    ], ref_levels=((0.0, ""),))


def _c_atr(bars, params):
    p = int(params.get("period", 14))
    s = ind.atr(bars, p)
    return IndicatorRender("own", [PlotSeries(f"ATR {p}", _arr(s), "line", theme.INDICATOR_COLORS["atr"])])


def _c_adx(bars, params):
    p = int(params.get("period", 14))
    s = ind.adx(bars, p)
    return IndicatorRender(
        "own", [PlotSeries(f"ADX {p}", _arr(s), "line", theme.INDICATOR_COLORS["adx"])],
        ref_levels=((25.0, "25"),))


def _c_cci(bars, params):
    p = int(params.get("period", 20))
    s = ind.cci(bars, p)
    return IndicatorRender(
        "own", [PlotSeries(f"CCI {p}", _arr(s), "line", theme.INDICATOR_COLORS["cci"])],
        ref_levels=((100.0, "100"), (-100.0, "-100")))


def _c_williams(bars, params):
    p = int(params.get("period", 14))
    s = ind.williams_r(bars, p)
    return IndicatorRender(
        "own", [PlotSeries(f"Williams %R {p}", _arr(s), "line", theme.INDICATOR_COLORS["williams_r"])],
        ref_levels=((-20.0, "-20"), (-80.0, "-80")), y_range=(-100, 0))


def _c_stochastic(bars, params):
    w = int(params.get("period", 14))
    smooth = int(params.get("smooth", 3))
    k, d = ind.stochastic(bars, w, smooth)
    return IndicatorRender("own", [
        PlotSeries(f"%K {w}", _arr(k), "line", theme.INDICATOR_COLORS["stoch_k"]),
        PlotSeries(f"%D {smooth}", _arr(d), "line", theme.INDICATOR_COLORS["stoch_d"]),
    ], ref_levels=((20.0, "20"), (80.0, "80")), y_range=(0, 100))


def _c_obv(bars, params):
    s = ind.obv(bars)
    return IndicatorRender("own", [PlotSeries("OBV", _arr(s), "line", theme.INDICATOR_COLORS["obv"])])


# --------------------------------------------------------------------------
# Built-in registry
# --------------------------------------------------------------------------

def _P(name, label, default, lo=1, hi=1000, is_int=True):
    return ParamDef(name, label, default, lo, hi, is_int)


_BUILTINS: tuple[IndicatorSpec, ...] = (
    # ---- Overlays ----
    IndicatorSpec("sma", "SMA", "Overlay", _c_sma, (_P("period", "Period", 50),), warmup_bars=50),
    IndicatorSpec("ema", "EMA", "Overlay", _c_ema, (_P("period", "Period", 21),), warmup_bars=21),
    IndicatorSpec("wma", "WMA", "Overlay", _c_wma, (_P("period", "Period", 20),), warmup_bars=20),
    IndicatorSpec("vwap", "VWAP", "Overlay", _c_vwap, (_P("period", "Period", 20),), warmup_bars=20),
    IndicatorSpec("bollinger", "Bollinger", "Overlay", _c_bollinger,
                  (_P("period", "Period", 20), _P("num_std", "Std devs", 2.0, 0.5, 5, is_int=False)),
                  warmup_bars=20),
    IndicatorSpec("keltner", "Keltner", "Overlay", _c_keltner,
                  (_P("period", "Period", 20), _P("mult", "ATR mult", 2.0, 0.5, 5, is_int=False)),
                  warmup_bars=20),
    IndicatorSpec("donchian", "Donchian", "Overlay", _c_donchian,
                  (_P("period", "Period", 20),), warmup_bars=20),
    IndicatorSpec("ichimoku", "Ichimoku", "Overlay", _c_ichimoku, (), warmup_bars=78),
    # ---- Momentum ----
    IndicatorSpec("rsi", "RSI", "Momentum", _c_rsi, (_P("period", "Period", 14),), warmup_bars=14),
    IndicatorSpec("macd", "MACD", "Momentum", _c_macd,
                  (_P("fast", "Fast", 12), _P("slow", "Slow", 26), _P("signal", "Signal", 9)),
                  warmup_bars=35),
    IndicatorSpec("stochastic", "Stochastic", "Momentum", _c_stochastic,
                  (_P("period", "Period", 14), _P("smooth", "Smooth", 3)), warmup_bars=17),
    IndicatorSpec("williams_r", "Williams %R", "Momentum", _c_williams,
                  (_P("period", "Period", 14),), warmup_bars=14),
    IndicatorSpec("cci", "CCI", "Momentum", _c_cci, (_P("period", "Period", 20),), warmup_bars=20),
    # ---- Trend ----
    IndicatorSpec("adx", "ADX", "Trend", _c_adx, (_P("period", "Period", 14),), warmup_bars=28),
    # ---- Volatility ----
    IndicatorSpec("atr", "ATR", "Volatility", _c_atr, (_P("period", "Period", 14),), warmup_bars=14),
    # ---- Volume ----
    IndicatorSpec("obv", "OBV", "Volume", _c_obv, (), warmup_bars=1),
)

_BUILTIN_BY_KEY = {spec.key: spec for spec in _BUILTINS}


def builtin_indicators() -> dict[str, IndicatorSpec]:
    return dict(_BUILTIN_BY_KEY)


def _custom_spec(definition: dict) -> IndicatorSpec:
    """Compile one saved custom-indicator definition into an IndicatorSpec whose
    compute runs its step pipeline — indistinguishable from a built-in to the
    chart. `definition`: {"name", "pane", "steps"}."""
    from app.charts import custom_eval as ce   # lazy: custom_eval imports registry

    name = definition.get("name", "Custom")
    pane = definition.get("pane", "own")
    steps = definition.get("steps") or []
    key = f"custom:{name}"

    def compute(bars, params, _steps=steps, _pane=pane, _name=name):
        return ce.evaluate_pipeline(_steps, bars, pane=_pane, name=_name,
                                    color=theme.INDICATOR_COLORS["custom"])

    return IndicatorSpec(key=key, label=name, category="Custom", compute=compute,
                         params=(), warmup_bars=0, builtin=False)


def user_indicators(state: dict | None = None) -> dict[str, IndicatorSpec]:
    """User-defined (custom) indicators, compiled from saved step pipelines in
    state.json (see app/ui/chart_presets.py). A malformed definition is skipped
    rather than breaking the whole registry."""
    from app.storage import load_state

    state = state if state is not None else load_state()
    out = {}
    for definition in state.get("chart_custom_indicators", {}).values():
        try:
            spec = _custom_spec(definition)
        except Exception:
            continue
        out[spec.key] = spec
    return out


def all_indicators(state: dict | None = None) -> dict[str, IndicatorSpec]:
    merged = builtin_indicators()
    merged.update(user_indicators(state))
    return merged


def get_indicator(key: str, state: dict | None = None) -> IndicatorSpec | None:
    return all_indicators(state).get(key)


def is_builtin(key: str) -> bool:
    return key in _BUILTIN_BY_KEY
