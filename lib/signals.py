"""Automatic signal detection from whatever indicators are currently active.

Every detector reads the frames already computed by :mod:`lib.registry`, so a
signal can only fire for an indicator the user has actually added to the chart.
That is deliberate: it keeps the markers explainable ("this fired because of
*that* line") instead of dumping a fixed screen of alerts onto every chart.

Detectors return rows with:

``date``       bar the signal fired on
``type``       signal-type key, used for the per-type toggles
``label``      short name shown in the legend/hover
``detail``     one line of context (which lines, what values)
``direction``  ``bull`` / ``bear`` / ``neutral`` -- controls marker colour
``side``       ``above`` / ``below`` -- which side of the bar to draw on
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lib.data import Bars
from lib.registry import IndicatorResult

BULL = "#26a69a"
BEAR = "#ef5350"
NEUTRAL = "#f6c445"

DIRECTION_COLORS = {"bull": BULL, "bear": BEAR, "neutral": NEUTRAL}

# Distinct glyph per family so overlapping signals stay tellable apart.
MARKER_SYMBOLS = {
    "ma_cross": "star",
    "macd_cross": "triangle-up",
    "macd_zero": "triangle-right",
    "rsi_zone": "circle",
    "stoch_cross": "diamond",
    "bb_break": "x",
    "bb_squeeze": "square",
    "adx_trend": "hexagon",
    "psar_flip": "arrow-up",
    "supertrend_flip": "pentagon",
    "willr_zone": "cross",
}


@dataclass(frozen=True)
class SignalType:
    key: str
    label: str
    description: str
    requires: tuple[str, ...]      # indicator keys that must be on the chart


SIGNAL_TYPES: dict[str, SignalType] = {t.key: t for t in [
    SignalType("ma_cross", "Golden / death cross",
               "A faster moving average crossing a slower one.", ("sma", "ema")),
    SignalType("macd_cross", "MACD signal cross",
               "MACD line crossing its signal line.", ("macd",)),
    SignalType("macd_zero", "MACD zero cross",
               "MACD line crossing zero (the two EMAs swapping order).", ("macd",)),
    SignalType("rsi_zone", "RSI overbought / oversold",
               "RSI crossing into or out of its threshold zones.", ("rsi",)),
    SignalType("stoch_cross", "Stochastic cross in zone",
               "%K crossing %D while inside the overbought/oversold zone.", ("stoch",)),
    SignalType("bb_break", "Bollinger band break",
               "A close beyond the upper or lower band.", ("bbands",)),
    SignalType("bb_squeeze", "Bollinger squeeze",
               "Bandwidth reaching a multi-month low: a volatility coil.", ("bbands",)),
    SignalType("adx_trend", "ADX trend onset",
               "ADX rising up through its threshold.", ("adx",)),
    SignalType("psar_flip", "Parabolic SAR flip",
               "SAR jumping to the other side of price.", ("psar",)),
    SignalType("supertrend_flip", "Supertrend flip",
               "Supertrend changing direction.", ("supertrend",)),
    SignalType("willr_zone", "Williams %R overbought / oversold",
               "%R crossing its threshold levels.", ("willr",)),
]}

COLUMNS = ["date", "type", "label", "detail", "direction", "side"]


# --------------------------------------------------------------------------
# crossing primitives
# --------------------------------------------------------------------------

def cross_above(a: pd.Series, b: pd.Series | float) -> pd.Series:
    """True on the bar where ``a`` finishes above ``b`` having been at or below."""
    other = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    prev_a, prev_b = a.shift(1), other.shift(1)
    return (a > other) & (prev_a <= prev_b) & a.notna() & prev_a.notna() & other.notna()


def cross_below(a: pd.Series, b: pd.Series | float) -> pd.Series:
    other = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
    prev_a, prev_b = a.shift(1), other.shift(1)
    return (a < other) & (prev_a >= prev_b) & a.notna() & prev_a.notna() & other.notna()


def _rows(mask: pd.Series, type_key: str, label: str, direction: str, side: str,
          detail: pd.Series | str) -> list[dict]:
    """Materialise the True bars of ``mask`` as event dicts."""
    if mask is None or not mask.any():
        return []
    dates = mask.index[mask.fillna(False).to_numpy()]
    if isinstance(detail, pd.Series):
        details = detail.reindex(dates)
        texts = [("" if pd.isna(v) else str(v)) for v in details]
    else:
        texts = [detail] * len(dates)
    return [
        {"date": d, "type": type_key, "label": label, "detail": t,
         "direction": direction, "side": side}
        for d, t in zip(dates, texts)
    ]


def _line_of(result: IndicatorResult) -> pd.Series:
    """The single plotted value of a one-line indicator result."""
    return result.data[result.data.columns[0]]


# --------------------------------------------------------------------------
# per-indicator detectors
# --------------------------------------------------------------------------

def _ma_pair(results: list[IndicatorResult], fast_id: str | None,
             slow_id: str | None) -> tuple[IndicatorResult, IndicatorResult] | None:
    """Pick the fast/slow moving-average pair to test for a cross.

    Explicit ids win.  Otherwise fall back to the shortest and longest visible
    moving average, which turns the canonical 5/50/200 setup into a 5-vs-200
    cross without the user configuring anything.
    """
    mas = [r for r in results if r.key in ("sma", "ema")]
    if len(mas) < 2:
        return None
    by_id = {r.spec_id: r for r in mas}
    if fast_id in by_id and slow_id in by_id and fast_id != slow_id:
        return by_id[fast_id], by_id[slow_id]
    ordered = sorted(mas, key=lambda r: r.params.get("length", 0))
    return ordered[0], ordered[-1]


def _detect_ma_cross(bars, results, cfg):
    pair = _ma_pair(results, cfg.get("ma_fast_id"), cfg.get("ma_slow_id"))
    if pair is None:
        return []
    fast, slow = pair
    if fast.params.get("length", 0) > slow.params.get("length", 0):
        fast, slow = slow, fast
    f, s = _line_of(fast), _line_of(slow)
    detail = f"{fast.label} vs {slow.label}"
    return (
        _rows(cross_above(f, s), "ma_cross", "Golden cross", "bull", "below", detail)
        + _rows(cross_below(f, s), "ma_cross", "Death cross", "bear", "above", detail)
    )


def _detect_macd(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "macd"):
        line, sig = r.data["macd"], r.data["signal"]
        out += _rows(cross_above(line, sig), "macd_cross", "MACD cross up", "bull", "below", r.label)
        out += _rows(cross_below(line, sig), "macd_cross", "MACD cross down", "bear", "above", r.label)
        out += _rows(cross_above(line, 0.0), "macd_zero", "MACD above zero", "bull", "below", r.label)
        out += _rows(cross_below(line, 0.0), "macd_zero", "MACD below zero", "bear", "above", r.label)
    return out


def _detect_rsi(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "rsi"):
        rsi = r.data["rsi"]
        ob, os_ = r.params["overbought"], r.params["oversold"]
        out += _rows(cross_above(rsi, ob), "rsi_zone", f"RSI > {ob:g}", "bear", "above",
                     f"{r.label} entered overbought")
        out += _rows(cross_below(rsi, os_), "rsi_zone", f"RSI < {os_:g}", "bull", "below",
                     f"{r.label} entered oversold")
    return out


def _detect_stoch(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "stoch"):
        k, d = r.data["k"], r.data["d"]
        ob, os_ = r.params["overbought"], r.params["oversold"]
        # Only crosses that happen inside a zone count -- mid-range %K/%D
        # crosses fire constantly and carry almost no information.
        bull = cross_above(k, d) & (k <= os_)
        bear = cross_below(k, d) & (k >= ob)
        out += _rows(bull, "stoch_cross", "Stoch cross up (oversold)", "bull", "below", r.label)
        out += _rows(bear, "stoch_cross", "Stoch cross down (overbought)", "bear", "above", r.label)
    return out


def _detect_bbands(bars, results, cfg):
    out = []
    close = bars.frame["close"]
    for r in (r for r in results if r.key == "bbands"):
        upper, lower = r.data["upper"], r.data["lower"]
        # Direction is deliberately neutral: a close outside a band is either
        # exhaustion or a breakout, and the band alone cannot tell you which.
        out += _rows(cross_above(close, upper), "bb_break", "Close above upper band",
                     "neutral", "above", r.label)
        out += _rows(cross_below(close, lower), "bb_break", "Close below lower band",
                     "neutral", "below", r.label)
        squeeze = r.data["squeeze"] > 0
        onset = squeeze & ~squeeze.shift(1, fill_value=False).astype(bool)
        out += _rows(onset, "bb_squeeze", "Bollinger squeeze", "neutral", "below",
                     f"{r.label} bandwidth at a {r.params['squeeze_lookback']}-bar low")
    return out


def _detect_adx(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "adx"):
        adx, plus, minus = r.data["adx"], r.data["plus_di"], r.data["minus_di"]
        threshold = r.params["threshold"]
        rising = adx > adx.shift(1)
        onset = cross_above(adx, threshold) & rising
        bull = onset & (plus > minus)
        bear = onset & (plus <= minus)
        out += _rows(bull, "adx_trend", f"ADX > {threshold:g} (+DI leads)", "bull", "below",
                     f"{r.label} trend strengthening")
        out += _rows(bear, "adx_trend", f"ADX > {threshold:g} (-DI leads)", "bear", "above",
                     f"{r.label} trend strengthening")
    return out


def _detect_psar(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "psar"):
        flip = r.data["reversal"] > 0
        to_long = flip & r.data["long"].notna()
        to_short = flip & r.data["short"].notna()
        out += _rows(to_long, "psar_flip", "SAR flip up", "bull", "below", r.label)
        out += _rows(to_short, "psar_flip", "SAR flip down", "bear", "above", r.label)
    return out


def _detect_supertrend(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "supertrend"):
        direction = r.data["direction"]
        changed = direction != direction.shift(1)
        # Bar 0 has no previous direction; it is a seed, not a flip.
        changed.iloc[:1] = False
        out += _rows(changed & (direction > 0), "supertrend_flip", "Supertrend up",
                     "bull", "below", r.label)
        out += _rows(changed & (direction < 0), "supertrend_flip", "Supertrend down",
                     "bear", "above", r.label)
    return out


def _detect_willr(bars, results, cfg):
    out = []
    for r in (r for r in results if r.key == "willr"):
        wr = r.data["willr"]
        ob, os_ = r.params["overbought"], r.params["oversold"]
        out += _rows(cross_above(wr, ob), "willr_zone", f"%R > {ob:g}", "bear", "above",
                     f"{r.label} entered overbought")
        out += _rows(cross_below(wr, os_), "willr_zone", f"%R < {os_:g}", "bull", "below",
                     f"{r.label} entered oversold")
    return out


DETECTORS = (
    _detect_ma_cross, _detect_macd, _detect_rsi, _detect_stoch,
    _detect_bbands, _detect_adx, _detect_psar, _detect_supertrend, _detect_willr,
)


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------

def available_types(results: list[IndicatorResult]) -> list[SignalType]:
    """Signal types whose required indicators are actually on the chart."""
    present = {r.key for r in results}
    ma_count = sum(1 for r in results if r.key in ("sma", "ema"))
    out = []
    for st in SIGNAL_TYPES.values():
        if st.key == "ma_cross":
            if ma_count >= 2:
                out.append(st)
        elif present.intersection(st.requires):
            out.append(st)
    return out


def detect(bars: Bars, results: list[IndicatorResult], cfg: dict | None = None,
           enabled: set[str] | None = None) -> pd.DataFrame:
    """Run every applicable detector and return events inside the view window.

    Detection runs over the full history (so a cross on the first visible bar
    is judged against the bar before it, not against nothing) and only the
    results are clipped to the display window.
    """
    cfg = cfg or {}
    events: list[dict] = []
    for detector in DETECTORS:
        events.extend(detector(bars, results, cfg))

    if not events:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.DataFrame(events, columns=COLUMNS)
    if enabled is not None:
        df = df[df["type"].isin(enabled)]
    df = df[df["date"] >= bars.view_start]
    return df.sort_values("date").reset_index(drop=True)


def place_markers(events: pd.DataFrame, bars: Bars) -> pd.DataFrame:
    """Add a ``y`` column positioning each marker just off its bar.

    Offset scales with the visible price range so markers sit clear of the
    candles at any price level, and identical-side signals on one bar are
    stacked rather than drawn on top of each other.
    """
    if events.empty:
        return events.assign(y=pd.Series(dtype="float64"))

    view = bars.view
    span = float(view["high"].max() - view["low"].min())
    if not np.isfinite(span) or span <= 0:
        span = float(view["close"].abs().mean() or 1.0)
    pad = span * 0.022

    highs = bars.frame["high"].reindex(events["date"]).to_numpy()
    lows = bars.frame["low"].reindex(events["date"]).to_numpy()
    above = (events["side"] == "above").to_numpy()

    # Stack repeats: 0, 1, 2 ... within each (date, side) group.
    rank = events.groupby(["date", "side"]).cumcount().to_numpy()
    offset = pad * (1.0 + rank)
    return events.assign(y=np.where(above, highs + offset, lows - offset))
