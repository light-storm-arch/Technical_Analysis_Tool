"""The indicator catalogue: metadata, defaults, and spec -> plottable result.

This module is the single source of truth that the sidebar widgets, the chart
builder, the signal engine and the reference page all read from.  Adding an
indicator means adding one :class:`IndicatorDef` here and one function in
``lib.indicators`` -- nothing else in the app needs to change.

A *spec* is the user's configured instance of an indicator and is what lives in
``st.session_state``::

    {"id": "sma-1", "key": "sma", "params": {"length": 50},
     "color": "#4c8dff", "visible": True}

Multiple specs of the same key coexist happily; that is how the canonical
5 / 50 / 200 SMA setup works.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
import streamlit as st

from lib import indicators as ind
from lib.data import Bars, CACHE_TTL, extend_index

# Colour-blind-safe-ish qualitative palette; new indicator instances cycle it.
PALETTE = [
    "#4c8dff", "#ff9f40", "#38c172", "#e05561", "#a78bfa",
    "#22c1c3", "#f6c445", "#f472b6", "#94a3b8", "#7c5cff",
]

UP = "#26a69a"
DOWN = "#ef5350"
MUTED = "#8b93a7"

CATEGORIES = ("Trend", "Momentum", "Volatility", "Volume")


# --------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Param:
    """One user-editable knob, rendered as a sidebar widget."""

    key: str
    label: str
    kind: str                      # "int" | "float" | "date" | "bool"
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    step: float | int | None = None
    help: str = ""


@dataclass(frozen=True)
class IndicatorDef:
    key: str
    label: str
    category: str
    pane: str                      # "price" for overlays, else a subplot key
    params: tuple[Param, ...]
    compute: Callable[..., pd.DataFrame]
    build: Callable[..., list]     # (result_frame, spec, ctx) -> list[Trace]
    needs_volume: bool = False
    hlines: Callable[[dict], list] | None = None
    yrange: tuple[float, float] | None = None
    pane_label: str = ""
    summary: str = ""

    @property
    def is_overlay(self) -> bool:
        return self.pane == "price"

    def defaults(self) -> dict[str, Any]:
        return {p.key: p.default for p in self.params}


@dataclass
class Trace:
    """A single plotted line/bar/marker set, in chart-library-neutral terms."""

    name: str
    y: pd.Series
    kind: str = "line"             # line | bar | markers
    color: str | None = None
    width: float = 1.6
    dash: str | None = None
    fill: str | None = None        # "tonexty" to shade to the previous trace
    fillcolor: str | None = None
    opacity: float = 1.0
    marker_size: float = 5.0
    marker_symbol: str = "circle"
    colors: pd.Series | None = None   # per-bar colours, for bar traces
    legend: bool = True
    hover: bool = True                # False for invisible fill-helper traces


@dataclass
class HLine:
    y: float
    label: str
    color: str = MUTED
    dash: str = "dot"


@dataclass
class IndicatorResult:
    spec_id: str
    key: str
    label: str
    pane: str
    traces: list[Trace]
    data: pd.DataFrame
    hlines: list[HLine] = field(default_factory=list)
    yrange: tuple[float, float] | None = None
    params: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------
# helpers used by the build functions
# --------------------------------------------------------------------------

def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _band(frame: pd.DataFrame, color: str, name: str, shade: float = 0.10) -> list[Trace]:
    """Upper/lower band pair with a shaded interior and a dashed midline.

    Order matters: Plotly's ``tonexty`` fills to the *previous* trace, so the
    lower band must come directly after the upper one to shade the whole
    channel.  Putting the midline between them would fill only the bottom half.
    """
    traces = [
        Trace(f"{name} upper", frame["upper"], color=color, width=1.2),
        Trace(
            f"{name} lower", frame["lower"], color=color, width=1.2,
            fill="tonexty", fillcolor=_rgba(color, shade),
        ),
    ]
    if "mid" in frame:
        traces.append(Trace(f"{name} mid", frame["mid"], color=color, width=1.0, dash="dot"))
    return traces


# --------------------------------------------------------------------------
# per-indicator compute + build
# --------------------------------------------------------------------------

def _c_sma(df, p, ctx):
    return pd.DataFrame({"sma": ind.sma(df["close"], p["length"])})


def _c_ema(df, p, ctx):
    return pd.DataFrame({"ema": ind.ema(df["close"], p["length"])})


def _c_bbands(df, p, ctx):
    out = ind.bollinger(df["close"], p["length"], p["std"])
    out["squeeze"] = ind.bollinger_squeeze(out["bandwidth"], p["squeeze_lookback"]).astype(float)
    return out


def _c_keltner(df, p, ctx):
    return ind.keltner(df["high"], df["low"], df["close"],
                       p["ema_length"], p["atr_length"], p["multiplier"])


def _c_ichimoku(df, p, ctx):
    future = extend_index(df.index, p["displacement"], ctx["timeframe"])
    return ind.ichimoku(df["high"], df["low"], df["close"], p["tenkan"], p["kijun"],
                        p["senkou_b"], p["displacement"], future_index=future)


def _c_psar(df, p, ctx):
    return ind.psar(df["high"], df["low"], p["step"], p["max_step"])


def _c_supertrend(df, p, ctx):
    return ind.supertrend(df["high"], df["low"], df["close"], p["length"], p["multiplier"])


def _c_avwap(df, p, ctx):
    anchor = p.get("anchor") or ctx["view_start"]
    return pd.DataFrame(
        {"vwap": ind.anchored_vwap(df["high"], df["low"], df["close"], df["volume"], anchor)}
    )


def _c_rsi(df, p, ctx):
    return pd.DataFrame({"rsi": ind.rsi(df["close"], p["length"])})


def _c_macd(df, p, ctx):
    return ind.macd(df["close"], p["fast"], p["slow"], p["signal"])


def _c_adx(df, p, ctx):
    return ind.adx(df["high"], df["low"], df["close"], p["length"])


def _c_stoch(df, p, ctx):
    return ind.stochastic(df["high"], df["low"], df["close"],
                          p["k"], p["smooth_k"], p["d"])


def _c_willr(df, p, ctx):
    return pd.DataFrame({"willr": ind.williams_r(df["high"], df["low"], df["close"], p["length"])})


def _c_atr(df, p, ctx):
    out = pd.DataFrame({"atr": ind.atr(df["high"], df["low"], df["close"], p["length"])})
    out["atr_pct"] = 100.0 * out["atr"] / df["close"]
    return out


def _c_obv(df, p, ctx):
    out = pd.DataFrame({"obv": ind.obv(df["close"], df["volume"])})
    if p["signal_length"] > 1:
        out["signal"] = ind.sma(out["obv"], p["signal_length"])
    return out


def _c_volume(df, p, ctx):
    out = pd.DataFrame({"volume": df["volume"].astype("float64")})
    if p["ma_length"] > 1:
        out["ma"] = ind.sma(df["volume"], p["ma_length"])
    out["up"] = (df["close"] >= df["open"]).astype(float)
    return out


def _b_single(col, fmt):
    """Build function for a one-line indicator."""
    def build(frame, spec, ctx):
        return [Trace(fmt(spec["params"]), frame[col], color=spec["color"])]
    return build


def _b_bbands(frame, spec, ctx):
    return _band(frame, spec["color"], "BB")


def _b_keltner(frame, spec, ctx):
    return _band(frame, spec["color"], "KC", shade=0.07)


def _b_ichimoku(frame, spec, ctx):
    color = spec["color"]
    a, b = frame["senkou_a"], frame["senkou_b"]
    # Two overlapping fills so the cloud is green where A > B and red where it
    # is not -- the sign of the cloud is the whole point of the indicator.
    bullish = a.where(a >= b)
    return [
        Trace("Senkou B", b, color=_rgba(DOWN, 0.55), width=1.0),
        Trace("Senkou A", a, color=_rgba(UP, 0.55), width=1.0,
              fill="tonexty", fillcolor=_rgba(DOWN, 0.10)),
        # Two invisible traces re-shade the region where A > B green, on top of
        # the red fill above. They carry no information of their own, so they
        # are kept out of both the legend and the hover box.
        Trace("cloud-floor", b.where(a >= b), color="rgba(0,0,0,0)", width=0.1,
              legend=False, hover=False),
        Trace("cloud-bull", bullish, color="rgba(0,0,0,0)", width=0.1,
              fill="tonexty", fillcolor=_rgba(UP, 0.16), legend=False, hover=False),
        Trace("Tenkan", frame["tenkan"], color=color, width=1.4),
        Trace("Kijun", frame["kijun"], color="#c0392b", width=1.4),
        Trace("Chikou", frame["chikou"], color=MUTED, width=1.1, dash="dot"),
    ]


def _b_psar(frame, spec, ctx):
    return [
        Trace("PSAR (up)", frame["long"], kind="markers", color=UP, marker_size=3.6),
        Trace("PSAR (down)", frame["short"], kind="markers", color=DOWN, marker_size=3.6),
    ]


def _b_supertrend(frame, spec, ctx):
    return [
        Trace("Supertrend (up)", frame["long"], color=UP, width=2.0),
        Trace("Supertrend (down)", frame["short"], color=DOWN, width=2.0),
    ]


def _b_macd(frame, spec, ctx):
    hist = frame["histogram"]
    return [
        Trace("Histogram", hist, kind="bar", opacity=0.55,
              colors=pd.Series(np.where(hist >= 0, UP, DOWN), index=hist.index)),
        Trace("MACD", frame["macd"], color=spec["color"], width=1.6),
        Trace("Signal", frame["signal"], color="#ff9f40", width=1.4),
    ]


def _b_adx(frame, spec, ctx):
    return [
        Trace("ADX", frame["adx"], color=spec["color"], width=2.0),
        Trace("+DI", frame["plus_di"], color=UP, width=1.2),
        Trace("-DI", frame["minus_di"], color=DOWN, width=1.2),
    ]


def _b_stoch(frame, spec, ctx):
    return [
        Trace("%K", frame["k"], color=spec["color"], width=1.6),
        Trace("%D", frame["d"], color="#ff9f40", width=1.3, dash="dash"),
    ]


def _b_obv(frame, spec, ctx):
    traces = [Trace("OBV", frame["obv"], color=spec["color"], width=1.5)]
    if "signal" in frame:
        traces.append(Trace("OBV MA", frame["signal"], color="#ff9f40", width=1.2, dash="dash"))
    return traces


def _b_volume(frame, spec, ctx):
    colors = pd.Series(np.where(frame["up"] > 0, _rgba(UP, 0.6), _rgba(DOWN, 0.6)),
                       index=frame.index)
    traces = [Trace("Volume", frame["volume"], kind="bar", colors=colors, legend=False)]
    if "ma" in frame:
        traces.append(Trace("Vol MA", frame["ma"], color=spec["color"], width=1.4))
    return traces


def _b_atr(frame, spec, ctx):
    return [Trace(f"ATR {spec['params']['length']}", frame["atr"], color=spec["color"])]


# --------------------------------------------------------------------------
# the catalogue
# --------------------------------------------------------------------------

def _p(key, label, kind, default, mn=None, mx=None, step=None, help=""):
    return Param(key, label, kind, default, mn, mx, step, help)


DEFINITIONS: dict[str, IndicatorDef] = {d.key: d for d in [
    IndicatorDef(
        key="sma", label="SMA", category="Trend", pane="price",
        params=(_p("length", "Period", "int", 20, 2, 400, 1,
                   "Bars averaged. Longer = smoother and slower."),),
        compute=_c_sma, build=_b_single("sma", lambda p: f"SMA {p['length']}"),
        summary="Unweighted average of the last N closes.",
    ),
    IndicatorDef(
        key="ema", label="EMA", category="Trend", pane="price",
        params=(_p("length", "Period", "int", 20, 2, 400, 1,
                   "Bars in the smoothing constant 2/(N+1)."),),
        compute=_c_ema, build=_b_single("ema", lambda p: f"EMA {p['length']}"),
        summary="Exponentially weighted average; reacts faster than SMA.",
    ),
    IndicatorDef(
        key="bbands", label="Bollinger Bands", category="Volatility", pane="price",
        params=(
            _p("length", "Period", "int", 20, 2, 200, 1, "Bars in the mean and the deviation."),
            _p("std", "Std dev", "float", 2.0, 0.5, 5.0, 0.1, "Band width in standard deviations."),
            _p("squeeze_lookback", "Squeeze lookback", "int", 126, 20, 500, 1,
               "Bars over which bandwidth must be at its lowest to flag a squeeze."),
        ),
        compute=_c_bbands, build=_b_bbands,
        summary="Moving average plus/minus N standard deviations.",
    ),
    IndicatorDef(
        key="keltner", label="Keltner Channels", category="Volatility", pane="price",
        params=(
            _p("ema_length", "EMA period", "int", 20, 2, 200, 1, "Centreline EMA length."),
            _p("atr_length", "ATR length", "int", 10, 2, 100, 1, "ATR length for the channel width."),
            _p("multiplier", "Multiplier", "float", 2.0, 0.5, 6.0, 0.1, "Channel width in ATRs."),
        ),
        compute=_c_keltner, build=_b_keltner,
        summary="EMA centreline plus/minus a multiple of ATR.",
    ),
    IndicatorDef(
        key="ichimoku", label="Ichimoku Cloud", category="Trend", pane="price",
        params=(
            _p("tenkan", "Tenkan", "int", 9, 2, 120, 1, "Conversion line lookback."),
            _p("kijun", "Kijun", "int", 26, 2, 240, 1, "Base line lookback."),
            _p("senkou_b", "Senkou B", "int", 52, 2, 480, 1, "Slow span lookback."),
            _p("displacement", "Displacement", "int", 26, 1, 120, 1,
               "How far the cloud is projected forward and chikou back."),
        ),
        compute=_c_ichimoku, build=_b_ichimoku,
        summary="Five lines giving trend, support/resistance and a forward-projected cloud.",
    ),
    IndicatorDef(
        key="psar", label="Parabolic SAR", category="Trend", pane="price",
        params=(
            _p("step", "Step (AF)", "float", 0.02, 0.001, 0.2, 0.001,
               "Acceleration increment per new extreme."),
            _p("max_step", "Max AF", "float", 0.2, 0.01, 1.0, 0.01,
               "Ceiling on the acceleration factor."),
        ),
        compute=_c_psar, build=_b_psar,
        summary="Trailing stop-and-reverse dots that accelerate toward price.",
    ),
    IndicatorDef(
        key="supertrend", label="Supertrend", category="Trend", pane="price",
        params=(
            _p("length", "ATR length", "int", 10, 2, 100, 1, "ATR lookback."),
            _p("multiplier", "Multiplier", "float", 3.0, 0.5, 10.0, 0.1, "Band offset in ATRs."),
        ),
        compute=_c_supertrend, build=_b_supertrend,
        summary="ATR-offset trailing band that flips side with the trend.",
    ),
    IndicatorDef(
        key="avwap", label="Anchored VWAP", category="Volume", pane="price",
        needs_volume=True,
        params=(_p("anchor", "Anchor date", "date", None, help=
                   "Accumulate from this date. Blank = start of the visible range."),),
        compute=_c_avwap, build=_b_single("vwap", lambda p: "Anchored VWAP"),
        summary="Volume-weighted average price accumulated from a chosen date.",
    ),
    IndicatorDef(
        key="rsi", label="RSI", category="Momentum", pane="rsi", pane_label="RSI",
        params=(
            _p("length", "Period", "int", 14, 2, 100, 1, "Bars in the average gain/loss."),
            _p("overbought", "Overbought", "float", 70.0, 50.0, 100.0, 1.0, ""),
            _p("oversold", "Oversold", "float", 30.0, 0.0, 50.0, 1.0, ""),
        ),
        compute=_c_rsi, build=_b_single("rsi", lambda p: f"RSI {p['length']}"),
        hlines=lambda p: [HLine(p["overbought"], "OB", DOWN), HLine(p["oversold"], "OS", UP),
                          HLine(50.0, "", MUTED, "dash")],
        yrange=(0, 100),
        summary="Normalised ratio of average gains to average losses.",
    ),
    IndicatorDef(
        key="macd", label="MACD", category="Momentum", pane="macd", pane_label="MACD",
        params=(
            _p("fast", "Fast EMA", "int", 12, 2, 100, 1, ""),
            _p("slow", "Slow EMA", "int", 26, 3, 200, 1, ""),
            _p("signal", "Signal EMA", "int", 9, 2, 100, 1, ""),
        ),
        compute=_c_macd, build=_b_macd,
        hlines=lambda p: [HLine(0.0, "", MUTED, "dash")],
        summary="Difference between two EMAs, with its own EMA as a signal line.",
    ),
    IndicatorDef(
        key="adx", label="ADX / DI", category="Trend", pane="adx", pane_label="ADX",
        params=(
            _p("length", "Period", "int", 14, 2, 100, 1, "Wilder smoothing length."),
            _p("threshold", "Threshold", "float", 25.0, 5.0, 60.0, 1.0,
               "ADX level above which the trend counts as strong."),
        ),
        compute=_c_adx, build=_b_adx,
        hlines=lambda p: [HLine(p["threshold"], "trend", MUTED)],
        yrange=(0, 100),
        summary="Trend strength (ADX) plus directional pressure (+DI / -DI).",
    ),
    IndicatorDef(
        key="stoch", label="Stochastic", category="Momentum", pane="stoch", pane_label="Stoch",
        params=(
            _p("k", "%K period", "int", 14, 2, 100, 1, "Lookback for the high/low range."),
            _p("smooth_k", "%K smoothing", "int", 3, 1, 20, 1, "SMA applied to raw %K."),
            _p("d", "%D period", "int", 3, 1, 20, 1, "SMA of %K giving the signal line."),
            _p("overbought", "Overbought", "float", 80.0, 50.0, 100.0, 1.0, ""),
            _p("oversold", "Oversold", "float", 20.0, 0.0, 50.0, 1.0, ""),
        ),
        compute=_c_stoch, build=_b_stoch,
        hlines=lambda p: [HLine(p["overbought"], "OB", DOWN), HLine(p["oversold"], "OS", UP)],
        yrange=(0, 100),
        summary="Where the close sits inside its recent high-low range.",
    ),
    IndicatorDef(
        key="willr", label="Williams %R", category="Momentum", pane="willr", pane_label="%R",
        params=(
            _p("length", "Period", "int", 14, 2, 100, 1, "Lookback for the high/low range."),
            _p("overbought", "Overbought", "float", -20.0, -50.0, 0.0, 1.0, ""),
            _p("oversold", "Oversold", "float", -80.0, -100.0, -50.0, 1.0, ""),
        ),
        compute=_c_willr, build=_b_single("willr", lambda p: f"%R {p['length']}"),
        hlines=lambda p: [HLine(p["overbought"], "OB", DOWN), HLine(p["oversold"], "OS", UP)],
        yrange=(-100, 0),
        summary="Inverted stochastic: distance from the period high.",
    ),
    IndicatorDef(
        key="atr", label="ATR", category="Volatility", pane="atr", pane_label="ATR",
        params=(_p("length", "Period", "int", 14, 2, 100, 1, "Wilder smoothing length."),),
        compute=_c_atr, build=_b_atr,
        summary="Average size of a bar's true range: raw volatility, no direction.",
    ),
    IndicatorDef(
        key="obv", label="OBV", category="Volume", pane="obv", pane_label="OBV",
        needs_volume=True,
        params=(_p("signal_length", "Signal MA", "int", 20, 0, 200, 1,
                   "Length of the optional OBV moving average (0 to hide)."),),
        compute=_c_obv, build=_b_obv,
        summary="Running total of volume signed by the direction of the close.",
    ),
    IndicatorDef(
        key="volume", label="Volume", category="Volume", pane="volume", pane_label="Vol",
        needs_volume=True,
        params=(_p("ma_length", "Volume MA", "int", 20, 0, 200, 1,
                   "Length of the volume moving average (0 to hide)."),),
        compute=_c_volume, build=_b_volume,
        summary="Raw traded volume, coloured by the bar's direction.",
    ),
]}

def available_keys(bars: Bars | None) -> list[str]:
    """Indicator keys that make sense for the loaded series.

    Volume-based indicators are dropped for ratios (a ratio has no volume) and
    for any symbol Yahoo reports without volume.
    """
    if bars is None:
        return list(DEFINITIONS)
    if bars.has_volume:
        return list(DEFINITIONS)
    return [k for k, d in DEFINITIONS.items() if not d.needs_volume]


def spec_title(spec: dict) -> str:
    """Human label for a configured instance, e.g. ``SMA 50`` or ``MACD 12/26/9``."""
    definition = DEFINITIONS[spec["key"]]
    params = spec.get("params", {})
    numeric = [
        params[p.key] for p in definition.params
        if p.kind in ("int", "float") and p.key in params
        and p.key not in ("overbought", "oversold", "threshold", "squeeze_lookback")
    ]
    if not numeric:
        return definition.label
    pretty = "/".join(f"{v:g}" for v in numeric)
    return f"{definition.label} {pretty}"


def new_spec(key: str, index: int = 0, params: dict | None = None) -> dict:
    """Build a fresh spec pre-filled with the documented defaults."""
    definition = DEFINITIONS[key]
    merged = definition.defaults()
    if params:
        merged.update({k: v for k, v in params.items() if k in merged})
    return {
        "id": f"{key}-{index}",
        "key": key,
        "params": merged,
        "color": PALETTE[index % len(PALETTE)],
        "visible": True,
    }


# --------------------------------------------------------------------------
# computation
# --------------------------------------------------------------------------

def _params_key(params: dict) -> str:
    """Stable, hashable rendering of a params dict for the cache key."""
    return json.dumps(params, sort_keys=True, default=str)


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def _compute(frame: pd.DataFrame, key: str, params_key: str, timeframe: str,
             view_start: pd.Timestamp) -> pd.DataFrame:
    """Cached numeric core.  Keyed on the bars plus the exact parameter set.

    Computed over the *full* history, never the visible slice, so indicators are
    warmed up at the left edge of the chart.
    """
    params = json.loads(params_key)
    definition = DEFINITIONS[key]
    # JSON round-trips ints as ints but dates as strings; restore what we know.
    for p in definition.params:
        if p.kind == "date" and params.get(p.key):
            params[p.key] = pd.Timestamp(params[p.key])
        elif p.kind == "int" and params.get(p.key) is not None:
            params[p.key] = int(params[p.key])
    ctx = {"timeframe": timeframe, "view_start": view_start}
    return definition.compute(frame, params, ctx)


def compute_spec(bars: Bars, spec: dict) -> IndicatorResult:
    """Turn one configured spec into traces ready for the chart builder."""
    definition = DEFINITIONS[spec["key"]]
    frame = _compute(
        bars.frame, spec["key"], _params_key(spec["params"]),
        bars.timeframe, bars.view_start,
    )
    ctx = {"timeframe": bars.timeframe, "view_start": bars.view_start, "bars": bars}
    return IndicatorResult(
        spec_id=spec["id"],
        key=spec["key"],
        label=spec_title(spec),
        pane=definition.pane,
        traces=definition.build(frame, spec, ctx),
        data=frame,
        hlines=definition.hlines(spec["params"]) if definition.hlines else [],
        yrange=definition.yrange,
        params=dict(spec["params"]),
    )


def compute_all(bars: Bars, specs: list[dict]) -> list[IndicatorResult]:
    """Compute every visible spec, skipping ones the data cannot support."""
    allowed = set(available_keys(bars))
    results = []
    for spec in specs:
        if not spec.get("visible", True) or spec["key"] not in allowed:
            continue
        results.append(compute_spec(bars, spec))
    return results
