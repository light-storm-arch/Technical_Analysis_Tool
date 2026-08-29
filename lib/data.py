"""Market-data loading, resampling and ratio construction.

Everything here is cached with ``@st.cache_data`` (10 minute TTL) because
yfinance rate-limits aggressively and Streamlit re-runs the whole script on
every widget interaction.

Design note -- we fetch each ticker's **full daily history once** and slice
locally rather than re-fetching per lookback window.  Two reasons:

1.  Changing the lookback (or the timeframe) then costs zero network calls.
2.  Indicators are computed over the whole history and only the *display*
    window is sliced at the end, so a 200-period moving average is fully
    warmed up on the left edge of a 1-year chart instead of starting blank.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

CACHE_TTL = 600  # seconds

OHLCV = ["open", "high", "low", "close", "volume"]

TIMEFRAMES = ("Daily", "Weekly", "Monthly")

# 'W' alone anchors weekly bars on Sunday, which is never a trading day and
# makes every weekly candle carry a date the market was shut.  'W-FRI' labels
# the bar with the last weekday of the week instead.
RESAMPLE_RULES = {"Daily": None, "Weekly": "W-FRI", "Monthly": "ME"}

LOOKBACKS = {
    "1y": 365,
    "2y": 730,
    "5y": 1826,
    "10y": 3653,
    "max": None,
}

# Aggregation rules for resampling daily bars up to weekly/monthly.  Open is
# the first day's open, close the last day's close, high/low the extremes over
# the period, and volume the sum.  Doing it this way (rather than asking
# yfinance for weekly bars) keeps daily/weekly/monthly indicator values
# mutually consistent and puts the bucket boundaries under our control.
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


class DataError(RuntimeError):
    """Raised when a symbol cannot be loaded; surfaced to the user verbatim."""


def demo_mode() -> bool:
    """True when the app should synthesise prices instead of calling yfinance.

    Opt-in only, via ``TA_DEMO_DATA=1``.  It exists so the UI can be developed
    and demonstrated where Yahoo is unreachable.  It is never a silent
    fallback: fabricated prices in a tool used to make trading decisions would
    be far worse than an error message, so the app refuses to guess and the
    charts carry a permanent warning banner while it is on.
    """
    return os.environ.get("TA_DEMO_DATA", "").strip().lower() in {"1", "true", "yes"}


# --------------------------------------------------------------------------
# symbol parsing
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Symbol:
    """A chart subject: either one ticker, or a numerator/denominator ratio."""

    numerator: str
    denominator: str | None = None

    @property
    def is_ratio(self) -> bool:
        return self.denominator is not None

    @property
    def label(self) -> str:
        return f"{self.numerator}/{self.denominator}" if self.is_ratio else self.numerator

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.label


def parse_symbol(text: str) -> Symbol:
    """Parse ``"AAPL"`` or ``"VUG/VTV"`` into a :class:`Symbol`.

    Raises :class:`DataError` on empty input or more than one slash.
    """
    raw = (text or "").strip().upper()
    if not raw:
        raise DataError("Enter a ticker (e.g. `SPY`) or a ratio (e.g. `VUG/VTV`).")
    parts = [p.strip() for p in raw.split("/")]
    if len(parts) == 1:
        return Symbol(parts[0])
    if len(parts) == 2 and all(parts):
        return Symbol(parts[0], parts[1])
    raise DataError(f"Could not read `{raw}` — use `TICKER` or `NUMERATOR/DENOMINATOR`.")


# --------------------------------------------------------------------------
# fetching
# --------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flatten yfinance's occasionally-MultiIndex columns to lowercase OHLCV.

    yfinance returns ``MultiIndex`` columns even for a single ticker in recent
    versions, and has changed which level holds the field name more than once,
    so we look for the ticker on either level rather than assuming.
    """
    if isinstance(df.columns, pd.MultiIndex):
        for level in range(df.columns.nlevels):
            values = {str(v).upper() for v in df.columns.get_level_values(level)}
            if ticker.upper() in values:
                df = df.xs(ticker, axis=1, level=level, drop_level=True)
                break
        else:
            df = df.copy()
            df.columns = ["_".join(str(p) for p in col if p) for col in df.columns]

    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    # With auto_adjust=True there is no separate adj_close, but be tolerant.
    if "close" not in df.columns and "adj_close" in df.columns:
        df["close"] = df["adj_close"]
    return df


def _normalise_index(df: pd.DataFrame) -> pd.DataFrame:
    """Give the frame a sorted, unique, tz-naive, midnight-normalised index."""
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    if idx.tz is not None:
        # tz_localize(None) keeps the exchange-local wall time and drops the
        # offset; tz_convert(None) would shift to UTC and can move the date.
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _synthetic_history(ticker: str) -> pd.DataFrame:
    """Deterministic fake OHLCV for demo mode, seeded from the ticker name."""
    seed = int(hashlib.sha256(ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=3200)
    n = len(index)

    drift = rng.uniform(-0.0002, 0.0006)
    vol = rng.uniform(0.008, 0.022)
    # A slow sine term keeps the series trending in legible multi-month swings
    # instead of looking like pure noise, which makes indicators demo well.
    cycle = 0.0009 * np.sin(np.linspace(0, rng.uniform(6, 14) * np.pi, n))
    rets = rng.normal(drift, vol, n) + cycle
    close = float(rng.uniform(25, 320)) * np.exp(np.cumsum(rets))

    spread = np.abs(rng.normal(0, vol * 0.7, n)) * close
    open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, vol * 0.3, n))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.lognormal(mean=14.5, sigma=0.45, size=n).round()

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def fetch_history(ticker: str) -> pd.DataFrame:
    """Full available daily history for one ticker, adjusted, as lowercase OHLCV.

    Cached for ``CACHE_TTL`` seconds and keyed only on the ticker, so switching
    timeframe or lookback never touches the network.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise DataError("Empty ticker.")

    if demo_mode():
        return _synthetic_history(ticker)

    import yfinance as yf  # imported lazily so demo mode works without network

    try:
        raw = yf.download(
            ticker,
            period="max",
            interval="1d",
            auto_adjust=True,
            progress=False,
            actions=False,
            threads=False,
        )
    except Exception as exc:  # network, schema, rate-limit -- all look the same
        raise DataError(f"Could not download `{ticker}` from Yahoo Finance: {exc}") from exc

    if raw is None or raw.empty:
        raise DataError(
            f"Yahoo Finance returned no data for `{ticker}`. Check the symbol, "
            "or wait a moment if you have been rate-limited."
        )

    df = _normalise_index(_normalise_columns(raw, ticker))

    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise DataError(f"`{ticker}` came back without {', '.join(missing)}.")
    if "volume" not in df.columns:
        df["volume"] = np.nan

    df = df[OHLCV].astype("float64")
    df = df[df["close"].notna()]
    if df.empty:
        raise DataError(f"`{ticker}` has no usable closing prices.")
    return df


# --------------------------------------------------------------------------
# resampling / windowing
# --------------------------------------------------------------------------

@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate daily bars up to ``Weekly`` / ``Monthly`` (see :data:`AGG`)."""
    rule = RESAMPLE_RULES.get(timeframe)
    if rule is None:
        return df

    agg = {k: v for k, v in AGG.items() if k in df.columns}
    out = df.resample(rule).agg(agg)
    # Resampling manufactures empty buckets for market holidays / dead weeks.
    return out[out["close"].notna()]


def window_start(index: pd.DatetimeIndex, lookback: str) -> pd.Timestamp:
    """First timestamp of the visible window for a named lookback."""
    days = LOOKBACKS.get(lookback)
    if days is None or len(index) == 0:
        return index[0] if len(index) else pd.Timestamp.min
    return max(index[0], index[-1] - pd.Timedelta(days=days))


def extend_index(index: pd.DatetimeIndex, periods: int, timeframe: str) -> pd.DatetimeIndex:
    """``periods`` future timestamps after ``index``, spaced like the timeframe.

    Needed so Ichimoku's forward-shifted cloud has somewhere to land: without
    real future dates on the x-axis the projection is silently truncated.
    """
    if periods <= 0 or len(index) == 0:
        return pd.DatetimeIndex([])
    last = index[-1]
    if timeframe == "Weekly":
        return pd.date_range(last, periods=periods + 1, freq="W-FRI")[1:]
    if timeframe == "Monthly":
        return pd.date_range(last, periods=periods + 1, freq="ME")[1:]
    return pd.date_range(last, periods=periods + 1, freq="B")[1:]


# --------------------------------------------------------------------------
# ratios
# --------------------------------------------------------------------------

@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def build_ratio(numerator: pd.DataFrame, denominator: pd.DataFrame) -> pd.DataFrame:
    """Synthetic OHLC for ``numerator / denominator`` on their shared dates.

    The two series are inner-joined on date, so a ratio of instruments with
    different histories simply starts where both exist.

    A synthetic bar is built field-by-field (open/open, high/high, ...) and then
    made internally consistent: ``high_a / high_b`` is *not* the true high of
    the ratio (the ratio's intraday extremes depend on when each leg made its
    own extreme, which daily bars do not record), and it can even come out
    below ``low_a / low_b``.  So high/low are recomputed as the max/min of the
    four synthetic values, which keeps every candle well-formed and honest
    about being an approximation.  ``close`` is exact; only the wick is a
    guess -- which is why ratio mode defaults to a line chart.

    Volume is left as NaN: the volume of a ratio is not a defined quantity.
    """
    joined = numerator.join(denominator, how="inner", lsuffix="_n", rsuffix="_d")
    if joined.empty:
        raise DataError("Those two symbols share no overlapping trading days.")

    out = pd.DataFrame(index=joined.index)
    for field_name in ("open", "high", "low", "close"):
        den = joined[f"{field_name}_d"]
        # Guard against zero/negative denominators (bad ticks, pre-listing rows).
        out[field_name] = joined[f"{field_name}_n"] / den.where(den > 0)

    frame = out[["open", "high", "low", "close"]]
    out["high"] = frame.max(axis=1)
    out["low"] = frame.min(axis=1)
    out["volume"] = np.nan

    out = out[out["close"].notna()]
    if out.empty:
        raise DataError("The ratio has no valid bars (denominator was zero or missing).")
    return out[OHLCV]


# --------------------------------------------------------------------------
# top-level loader
# --------------------------------------------------------------------------

@dataclass
class Bars:
    """Everything the rest of the app needs to know about the loaded series."""

    symbol: Symbol
    timeframe: str
    frame: pd.DataFrame              # full history at `timeframe`, lowercase OHLCV
    view_start: pd.Timestamp         # left edge of the display window
    warnings: list[str] = field(default_factory=list)

    @property
    def is_ratio(self) -> bool:
        return self.symbol.is_ratio

    @property
    def has_volume(self) -> bool:
        """False for ratios, and for symbols Yahoo reports no volume on."""
        vol = self.frame.get("volume")
        return vol is not None and bool(vol.notna().any()) and bool((vol > 0).any())

    @property
    def view(self) -> pd.DataFrame:
        return self.frame.loc[self.view_start:]


def load_bars(symbol: Symbol, timeframe: str, lookback: str) -> Bars:
    """Fetch, resample and window a symbol or ratio."""
    warnings: list[str] = []

    if symbol.is_ratio:
        num = fetch_history(symbol.numerator)
        den = fetch_history(symbol.denominator)
        daily = build_ratio(num, den)
        overlap = len(daily)
        if overlap < len(num) or overlap < len(den):
            warnings.append(
                f"{symbol.label}: aligned on {overlap:,} shared trading days "
                f"({symbol.numerator} has {len(num):,}, {symbol.denominator} has {len(den):,})."
            )
    else:
        daily = fetch_history(symbol.numerator)

    frame = resample_ohlcv(daily, timeframe)
    if frame.empty:
        raise DataError(f"No {timeframe.lower()} bars available for {symbol.label}.")

    return Bars(
        symbol=symbol,
        timeframe=timeframe,
        frame=frame,
        view_start=window_start(frame.index, lookback),
        warnings=warnings,
    )
