"""Pure technical-indicator math.  No Streamlit, no I/O -- just pandas/numpy.

Why these are hand-rolled instead of delegating to pandas-ta
-----------------------------------------------------------
pandas-ta is only published for Python >= 3.12, as a 0.4.x beta, and that beta
already raises on Supertrend under pandas >= 3 (it integer-slices a
DatetimeIndex).  Pinning the whole app to a fragile, unmaintained beta to save a
few hundred lines of arithmetic is a bad trade, so every indicator below is
implemented from its documented formula.  ``tests/test_indicators.py``
cross-checks these against pandas-ta whenever it happens to be importable, and
against hard-coded reference values when it is not.

Conventions (spelled out because TA libraries genuinely disagree on them)
------------------------------------------------------------------------
* **Wilder smoothing (RMA)** is seeded with the simple average of the first
  ``length`` observations, then ``rma[i] = rma[i-1] + (x[i] - rma[i-1]) / length``.
* **EMA** is seeded the same way (SMA of the first ``length`` bars) with
  ``alpha = 2 / (length + 1)``.  This is what TradingView's ``ta.ema`` does.
  A ``.ewm(span=..., adjust=True)`` seed would differ for the first few dozen
  bars and then converge; we prefer the seeded form so values are reproducible.
* **Rolling standard deviation** uses ``ddof=0`` (population), matching
  TradingView and pandas-ta's Bollinger default.
* **True Range on the first bar** is ``high - low`` -- there is no previous
  close.  Some libraries emit NaN there instead.
* Every function returns values indexed exactly like its input, NaN during
  warm-up.  Nothing is silently forward-filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sma", "ema", "rma", "wma",
    "bollinger", "keltner", "true_range", "atr",
    "rsi", "macd", "adx", "stochastic", "williams_r",
    "obv", "volume_profile_ma", "anchored_vwap",
    "ichimoku", "psar", "supertrend",
    "bollinger_squeeze",
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _as_float(series: pd.Series) -> pd.Series:
    """Coerce to a float64 Series, preserving name and index."""
    if not isinstance(series, pd.Series):
        series = pd.Series(series)
    return series.astype("float64")


def _seeded_ewm(series: pd.Series, length: int, alpha: float) -> pd.Series:
    """Recursive smoother seeded with the SMA of the first ``length`` values.

    Leading NaNs are skipped, so this composes cleanly with indicators that
    feed it a differenced series.  Everything before the seed position is NaN.
    """
    s = _as_float(series)
    n = len(s)
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    if length < 1 or n == 0:
        return out

    valid = s.notna().to_numpy()
    if not valid.any():
        return out
    start = int(np.argmax(valid))          # position of first non-NaN
    seed_pos = start + length - 1
    if seed_pos >= n:
        return out

    seed = float(s.to_numpy(dtype="float64")[start:start + length].mean())
    if not np.isfinite(seed):
        return out

    # Blank everything up to the seed so ewm() starts exactly at seed_pos with
    # `seed` as its initial value, then let pandas run the recursion.
    primed = s.copy()
    primed.iloc[:seed_pos] = np.nan
    primed.iloc[seed_pos] = seed
    return primed.ewm(alpha=alpha, adjust=False, ignore_na=False).mean()


def sma(series: pd.Series, length: int) -> pd.Series:
    """Simple moving average."""
    return _as_float(series).rolling(length, min_periods=length).mean()


def ema(series: pd.Series, length: int) -> pd.Series:
    """Exponential moving average, SMA-seeded (TradingView convention)."""
    return _seeded_ewm(series, length, alpha=2.0 / (length + 1.0))


def rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder's smoothed moving average (alpha = 1 / length)."""
    return _seeded_ewm(series, length, alpha=1.0 / length)


def wma(series: pd.Series, length: int) -> pd.Series:
    """Linearly weighted moving average (used by HMA-style variants)."""
    weights = np.arange(1, length + 1, dtype="float64")
    return _as_float(series).rolling(length, min_periods=length).apply(
        lambda w: float(np.dot(w, weights) / weights.sum()), raw=True
    )


def _highest(series: pd.Series, length: int) -> pd.Series:
    return _as_float(series).rolling(length, min_periods=length).max()


def _lowest(series: pd.Series, length: int) -> pd.Series:
    return _as_float(series).rolling(length, min_periods=length).min()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Divide, mapping division by zero to NaN rather than +/-inf.

    Ratio series and flat-range bars both produce zero denominators; letting
    infinities through would blow up every downstream axis range.
    """
    den = _as_float(den)
    out = _as_float(num) / den.where(den != 0)
    return out.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------
# volatility / bands
# --------------------------------------------------------------------------

def bollinger(close: pd.Series, length: int = 20, std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands.

    Returns columns: lower, mid, upper, bandwidth, percent_b.
    ``bandwidth`` is (upper - lower) / mid, expressed as a fraction (not %).
    ``percent_b`` is where close sits inside the band: 0 = lower, 1 = upper.
    """
    c = _as_float(close)
    mid = c.rolling(length, min_periods=length).mean()
    dev = c.rolling(length, min_periods=length).std(ddof=0)
    upper = mid + std * dev
    lower = mid - std * dev
    return pd.DataFrame(
        {
            "lower": lower,
            "mid": mid,
            "upper": upper,
            "bandwidth": _safe_div(upper - lower, mid),
            "percent_b": _safe_div(c - lower, upper - lower),
        }
    )


def bollinger_squeeze(bandwidth: pd.Series, lookback: int = 126) -> pd.Series:
    """Boolean flag: bandwidth is at its lowest in ``lookback`` bars.

    This is the self-contained definition of a "squeeze" (a volatility low),
    as opposed to the Bollinger-inside-Keltner variant, which needs a second
    indicator's parameters to be meaningful.
    """
    bw = _as_float(bandwidth)
    floor = bw.rolling(lookback, min_periods=max(2, lookback // 4)).min()
    return (bw <= floor) & bw.notna()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """max(h - l, |h - prev_close|, |l - prev_close|); first bar is h - l."""
    h, l, c = _as_float(high), _as_float(low), _as_float(close)
    prev = c.shift(1)
    tr = pd.concat(
        [(h - l), (h - prev).abs(), (l - prev).abs()], axis=1
    ).max(axis=1, skipna=True)
    tr.iloc[:1] = (h - l).iloc[:1]
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    """Average True Range (Wilder-smoothed)."""
    return rma(true_range(high, low, close), length)


def keltner(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    ema_length: int = 20,
    atr_length: int = 10,
    multiplier: float = 2.0,
) -> pd.DataFrame:
    """Keltner Channels: EMA centreline +/- multiplier * ATR."""
    mid = ema(close, ema_length)
    band = multiplier * atr(high, low, close, atr_length)
    return pd.DataFrame({"lower": mid - band, "mid": mid, "upper": mid + band})


# --------------------------------------------------------------------------
# momentum
# --------------------------------------------------------------------------

def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's Relative Strength Index, 0-100."""
    delta = _as_float(close).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    # Bar 0 has no price change, so it stays NaN rather than being zero-filled:
    # rma() skips leading NaNs, which makes the Wilder seed the mean of the
    # first `length` *real* changes.  Zero-filling would dilute that seed and
    # shift it a bar early.
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)
    rs = _safe_div(avg_gain, avg_loss)
    out = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 means an unbroken run of up-bars -> RSI is exactly 100.
    out = out.where(avg_loss != 0, 100.0).where(avg_gain.notna())
    out.iloc[:length] = np.nan
    return out


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD line, signal line and histogram."""
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "histogram": line - sig})


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14
) -> pd.DataFrame:
    """Wilder's ADX with the directional indicators.

    Returns columns: adx, plus_di, minus_di.

    Wilder's original formulation accumulates +DM/-DM/TR with a running-sum
    smoother; that is RMA scaled by `length`, and the scale factor cancels in
    the +DI / -DI ratios, so RMA is used directly here.
    """
    h, l, c = _as_float(high), _as_float(low), _as_float(close)
    up = h.diff()
    down = -l.diff()
    # .where() would turn bar 0's NaN into 0.0 along with every genuine
    # no-movement bar, so the NaN mask is reapplied: directional movement is
    # undefined on bar 0, and keeping it NaN makes the Wilder seed the mean of
    # `length` real bars instead of diluting it with a fabricated zero.
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    # True Range *is* defined on bar 0 (as high - low), so it seeds one bar
    # earlier -- the same slight asymmetry TradingView's ta.dmi has.
    atr_ = rma(true_range(h, l, c), length)
    plus_di = 100.0 * _safe_div(rma(plus_dm, length), atr_)
    minus_di = 100.0 * _safe_div(rma(minus_dm, length), atr_)
    dx = 100.0 * _safe_div((plus_di - minus_di).abs(), plus_di + minus_di)
    return pd.DataFrame({"adx": rma(dx, length), "plus_di": plus_di, "minus_di": minus_di})


def stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k: int = 14,
    smooth_k: int = 3,
    d: int = 3,
) -> pd.DataFrame:
    """Stochastic oscillator.  Returns columns: k, d.

    ``k`` here is the *smoothed* %K (the "slow" stochastic most charts show);
    the unsmoothed line is returned as ``raw_k`` for reference.
    """
    hh = _highest(high, k)
    ll = _lowest(low, k)
    raw_k = 100.0 * _safe_div(_as_float(close) - ll, hh - ll)
    k_line = sma(raw_k, smooth_k) if smooth_k > 1 else raw_k
    return pd.DataFrame({"raw_k": raw_k, "k": k_line, "d": sma(k_line, d)})


def williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14
) -> pd.Series:
    """Williams %R, ranging -100 (at the period low) to 0 (at the period high)."""
    hh = _highest(high, length)
    ll = _lowest(low, length)
    return -100.0 * _safe_div(hh - _as_float(close), hh - ll)


# --------------------------------------------------------------------------
# volume
# --------------------------------------------------------------------------

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume: running total of volume signed by the close change."""
    c = _as_float(close)
    v = _as_float(volume).fillna(0.0)
    direction = np.sign(c.diff().fillna(0.0))
    return (direction * v).cumsum()


def volume_profile_ma(volume: pd.Series, length: int = 20) -> pd.Series:
    """Simple moving average of volume (the usual 'is this bar heavy?' line)."""
    return sma(volume, length)


def anchored_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    anchor: pd.Timestamp | None = None,
) -> pd.Series:
    """Volume-weighted average price accumulated from ``anchor`` forward.

    Genuine VWAP is an intraday statistic: it weights every *trade* by its size.
    On daily-or-slower bars the best available proxy is the typical price
    (H+L+C)/3 weighted by the bar's total volume, accumulated from the anchor.
    It answers "what is the average price paid since <date>?" to within the
    resolution of the bars, and it is what every charting package means by
    "anchored VWAP" on a daily chart -- but it is an approximation, and the
    Indicator Reference says so too.

    Bars before the anchor are NaN.
    """
    h, l, c = _as_float(high), _as_float(low), _as_float(close)
    v = _as_float(volume).fillna(0.0)
    typical = (h + l + c) / 3.0

    if anchor is None:
        mask = pd.Series(True, index=c.index)
    else:
        mask = pd.Series(c.index >= pd.Timestamp(anchor), index=c.index)

    pv = (typical * v).where(mask, 0.0).cumsum()
    vv = v.where(mask, 0.0).cumsum()
    return _safe_div(pv, vv).where(mask)


# --------------------------------------------------------------------------
# trend / stateful
# --------------------------------------------------------------------------

def ichimoku(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    tenkan: int = 9,
    kijun: int = 26,
    senkou_b: int = 52,
    displacement: int = 26,
    future_index: pd.Index | None = None,
) -> pd.DataFrame:
    """Ichimoku Kinko Hyo.

    Columns: tenkan, kijun, senkou_a, senkou_b, chikou.

    The two cloud spans are projected *forward* so they extend past the last
    price bar; chikou is projected *back* by the same amount, so it stops short
    of the last bar.  Pass ``future_index`` (see :func:`lib.data.extend_index`)
    to receive the projected cloud on an index that actually contains those
    future dates -- otherwise the forward shift falls off the end of the frame
    and the cloud looks truncated.

    Note on the off-by-one: ``displacement=26`` means "plotted 26 periods
    ahead *counting the current bar as the first*", i.e. a positional shift of
    25.  That is what TradingView's built-in Ichimoku Cloud does
    (``offset = displacement - 1``) and what pandas-ta does, so charts line up;
    sources that say "shift 26 bars" are describing the same indicator with the
    other counting convention.
    """
    shift = displacement - 1
    h, l = _as_float(high), _as_float(low)
    c = _as_float(close)

    conv = (_highest(h, tenkan) + _lowest(l, tenkan)) / 2.0
    base = (_highest(h, kijun) + _lowest(l, kijun)) / 2.0
    span_a = (conv + base) / 2.0
    span_b = (_highest(h, senkou_b) + _lowest(l, senkou_b)) / 2.0

    index = c.index
    if future_index is not None and len(future_index):
        index = index.append(pd.Index(future_index))

    out = pd.DataFrame(index=index, dtype="float64")
    out["tenkan"] = conv.reindex(index)
    out["kijun"] = base.reindex(index)
    # Forward projection: value computed at bar i is plotted at bar i+displacement.
    out["senkou_a"] = pd.Series(span_a.to_numpy(), index=index[:len(c)]).reindex(index).shift(shift)
    out["senkou_b"] = pd.Series(span_b.to_numpy(), index=index[:len(c)]).reindex(index).shift(shift)
    out["chikou"] = c.reindex(index).shift(-shift)
    return out


def psar(
    high: pd.Series,
    low: pd.Series,
    step: float = 0.02,
    max_step: float = 0.2,
) -> pd.DataFrame:
    """Wilder's Parabolic SAR.

    Columns: psar (the dot for every bar), long, short (the same dots split so
    they can be drawn in two colours), af, reversal (1 on the flip bar).

    This is a genuinely stateful recursion -- each bar's SAR depends on the
    running extreme point and acceleration factor -- so it is a plain loop.
    Initial direction is taken from the first two bars' directional movement,
    which is the convention pandas-ta and most charting packages use.
    """
    h = _as_float(high).to_numpy(dtype="float64")
    l = _as_float(low).to_numpy(dtype="float64")
    n = len(h)
    idx = _as_float(high).index

    empty = pd.DataFrame(
        {k: np.full(n, np.nan) for k in ("psar", "long", "short", "af")}, index=idx
    )
    empty["reversal"] = 0.0
    if n < 2:
        return empty

    # Seed direction: bar 1's -DM > 0 means the first move was down.
    up_move = h[1] - h[0]
    down_move = l[0] - l[1]
    falling = bool(down_move > up_move and down_move > 0)

    sar_out = np.full(n, np.nan)
    long_out = np.full(n, np.nan)
    short_out = np.full(n, np.nan)
    af_out = np.full(n, np.nan)
    rev_out = np.zeros(n)

    sar = h[0] if falling else l[0]
    ep = l[0] if falling else h[0]
    af = step

    for i in range(1, n):
        reverse = False
        candidate = sar + af * (ep - sar)

        if falling:
            if h[i] > candidate:
                reverse = True
            if l[i] < ep:
                ep = l[i]
                af = min(af + step, max_step)
            # SAR may not penetrate the prior one or two highs.
            candidate = max(candidate, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
        else:
            if l[i] < candidate:
                reverse = True
            if h[i] > ep:
                ep = h[i]
                af = min(af + step, max_step)
            candidate = min(candidate, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])

        if reverse:
            candidate = ep
            af = step
            falling = not falling
            ep = l[i] if falling else h[i]
            rev_out[i] = 1.0

        sar = candidate
        sar_out[i] = sar
        af_out[i] = af
        if falling:
            short_out[i] = sar
        else:
            long_out[i] = sar

    return pd.DataFrame(
        {
            "psar": sar_out,
            "long": long_out,
            "short": short_out,
            "af": af_out,
            "reversal": rev_out,
        },
        index=idx,
    )


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """Supertrend.

    Columns: supertrend (the active band), direction (+1 up / -1 down),
    long, short (the active band split by direction), upper, lower
    (the ratcheted bands).

    Also stateful: each band may only move in the direction that tightens it
    while the trend is unchanged, which is what stops the line whipsawing.
    """
    h, l, c = _as_float(high), _as_float(low), _as_float(close)
    hl2 = (h + l) / 2.0
    band = multiplier * atr(h, l, c, length)

    # copy=True: pandas 3 hands back read-only views, and the ratchet below
    # writes into these arrays in place.
    upper = (hl2 + band).to_numpy(dtype="float64", copy=True)
    lower = (hl2 - band).to_numpy(dtype="float64", copy=True)
    close_v = c.to_numpy(dtype="float64")
    n = len(close_v)

    direction = np.ones(n)
    trend = np.full(n, np.nan)
    long_out = np.full(n, np.nan)
    short_out = np.full(n, np.nan)

    for i in range(1, n):
        if np.isnan(upper[i]) or np.isnan(lower[i]):
            direction[i] = direction[i - 1]
            continue
        if close_v[i] > upper[i - 1]:
            direction[i] = 1.0
        elif close_v[i] < lower[i - 1]:
            direction[i] = -1.0
        else:
            direction[i] = direction[i - 1]
            # Ratchet: the trailing band only ever tightens toward price.
            if direction[i] > 0 and lower[i] < lower[i - 1]:
                lower[i] = lower[i - 1]
            if direction[i] < 0 and upper[i] > upper[i - 1]:
                upper[i] = upper[i - 1]

        if direction[i] > 0:
            trend[i] = long_out[i] = lower[i]
        else:
            trend[i] = short_out[i] = upper[i]

    return pd.DataFrame(
        {
            "supertrend": trend,
            "direction": direction,
            "long": long_out,
            "short": short_out,
            "upper": upper,
            "lower": lower,
        },
        index=c.index,
    )
