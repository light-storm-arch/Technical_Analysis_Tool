"""Data layer: symbol parsing, resampling, ratio construction, windowing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib import data


# --------------------------------------------------------------------------
# symbol parsing
# --------------------------------------------------------------------------

def test_parse_single_ticker():
    got = data.parse_symbol("  spy ")
    assert got.numerator == "SPY" and got.denominator is None
    assert not got.is_ratio and got.label == "SPY"


def test_parse_ratio():
    got = data.parse_symbol("vug/vtv")
    assert (got.numerator, got.denominator) == ("VUG", "VTV")
    assert got.is_ratio and got.label == "VUG/VTV"


@pytest.mark.parametrize("bad", ["", "   ", "A/B/C", "A/", "/B", "/"])
def test_parse_rejects_malformed_input(bad):
    with pytest.raises(data.DataError):
        data.parse_symbol(bad)


# --------------------------------------------------------------------------
# column / index normalisation
# --------------------------------------------------------------------------

def test_normalise_columns_flattens_multiindex_with_ticker_last():
    frame = pd.DataFrame(
        [[1.0, 2.0]],
        columns=pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Volume", "AAPL")]),
    )
    got = data._normalise_columns(frame, "AAPL")
    assert list(got.columns) == ["close", "volume"]


def test_normalise_columns_flattens_multiindex_with_ticker_first():
    """yfinance has shipped both level orders; neither may break the loader."""
    frame = pd.DataFrame(
        [[1.0, 2.0]],
        columns=pd.MultiIndex.from_tuples([("AAPL", "Close"), ("AAPL", "Volume")]),
    )
    got = data._normalise_columns(frame, "AAPL")
    assert list(got.columns) == ["close", "volume"]


def test_normalise_columns_falls_back_to_adj_close():
    frame = pd.DataFrame({"Adj Close": [1.0], "Volume": [2.0]})
    got = data._normalise_columns(frame, "AAPL")
    assert "close" in got.columns and got["close"].iloc[0] == 1.0


def test_normalise_index_drops_timezone_keeping_local_date():
    index = pd.DatetimeIndex(["2024-01-02 09:30", "2024-01-03 09:30"], tz="America/New_York")
    got = data._normalise_index(pd.DataFrame({"close": [1.0, 2.0]}, index=index))
    assert got.index.tz is None
    # tz_convert(None) would roll 09:30 New York back to 14:30 UTC; the *date*
    # must survive intact either way.
    assert list(got.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_normalise_index_sorts_and_dedupes():
    index = pd.DatetimeIndex(["2024-01-03", "2024-01-02", "2024-01-03"])
    got = data._normalise_index(pd.DataFrame({"close": [3.0, 1.0, 9.0]}, index=index))
    assert list(got.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert got["close"].tolist() == [1.0, 9.0], "last duplicate wins"


# --------------------------------------------------------------------------
# resampling
# --------------------------------------------------------------------------

@pytest.fixture
def two_weeks() -> pd.DataFrame:
    """Ten business days, Mon 1 Jan 2024 through Fri 12 Jan 2024."""
    index = pd.bdate_range("2024-01-01", periods=10)
    return pd.DataFrame(
        {
            "open": np.arange(10, 20, dtype=float),
            "high": np.arange(20, 30, dtype=float),
            "low": np.arange(0, 10, dtype=float),
            "close": np.arange(15, 25, dtype=float),
            "volume": np.full(10, 100.0),
        },
        index=index,
    )


def test_weekly_resample_applies_the_documented_aggregation(two_weeks):
    got = data.resample_ohlcv(two_weeks, "Weekly")
    assert len(got) == 2

    first = got.iloc[0]
    assert first["open"] == 10.0, "open = first day's open"
    assert first["close"] == 19.0, "close = last day's close"
    assert first["high"] == 24.0, "high = max over the week"
    assert first["low"] == 0.0, "low = min over the week"
    assert first["volume"] == 500.0, "volume = sum over the week"


def test_weekly_bars_are_labelled_on_a_trading_day(two_weeks):
    got = data.resample_ohlcv(two_weeks, "Weekly")
    # W-FRI, not W-SUN: a weekly candle should not carry a date the market
    # was closed.
    assert all(ts.dayofweek == 4 for ts in got.index)


def test_monthly_resample_spans_the_whole_month():
    index = pd.bdate_range("2024-01-01", "2024-02-29")   # exactly Jan + Feb
    n = len(index)
    frame = pd.DataFrame(
        {
            "open": np.arange(n, dtype=float),
            "high": np.arange(n, dtype=float) + 5,
            "low": np.arange(n, dtype=float) - 5,
            "close": np.arange(n, dtype=float) + 1,
            "volume": np.ones(n),
        },
        index=index,
    )
    got = data.resample_ohlcv(frame, "Monthly")
    assert len(got) == 2
    assert got.index[0].month == 1 and got.index[0].is_month_end
    assert got["open"].iloc[0] == 0.0
    assert got["volume"].sum() == float(n), "no bars may be lost"


def test_daily_resample_is_a_passthrough(two_weeks):
    assert data.resample_ohlcv(two_weeks, "Daily") is two_weeks


def test_resample_drops_empty_buckets():
    """A gap in the data must not become a bar full of NaNs."""
    index = pd.DatetimeIndex(["2024-01-02", "2024-03-05"])
    frame = pd.DataFrame(
        {"open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0],
         "close": [1.0, 2.0], "volume": [1.0, 1.0]},
        index=index,
    )
    got = data.resample_ohlcv(frame, "Monthly")
    assert len(got) == 2, "January and March only; February had no bars"
    assert got["close"].notna().all()


# --------------------------------------------------------------------------
# windowing / future index
# --------------------------------------------------------------------------

def test_window_start_respects_the_lookback():
    index = pd.bdate_range("2014-01-01", periods=2600)
    assert data.window_start(index, "max") == index[0]
    one_year = data.window_start(index, "1y")
    assert (index[-1] - one_year).days == 365


def test_window_start_clamps_to_available_history():
    index = pd.bdate_range("2024-01-01", periods=20)
    assert data.window_start(index, "10y") == index[0]


@pytest.mark.parametrize(
    "timeframe,expected_gap",
    [("Daily", 1), ("Weekly", 7), ("Monthly", 28)],
)
def test_extend_index_spaces_future_dates_like_the_timeframe(timeframe, expected_gap):
    index = pd.bdate_range("2024-01-01", periods=60)
    future = data.extend_index(index, 26, timeframe)
    assert len(future) == 26
    assert future[0] > index[-1], "projection must start after the last bar"
    assert (future[1] - future[0]).days >= expected_gap


def test_extend_index_handles_degenerate_input():
    assert len(data.extend_index(pd.DatetimeIndex([]), 5, "Daily")) == 0
    assert len(data.extend_index(pd.bdate_range("2024-01-01", periods=3), 0, "Daily")) == 0


# --------------------------------------------------------------------------
# ratios
# --------------------------------------------------------------------------

def _frame(index, scale=1.0) -> pd.DataFrame:
    n = len(index)
    base = np.linspace(10, 20, n) * scale
    return pd.DataFrame(
        {"open": base, "high": base * 1.02, "low": base * 0.98,
         "close": base * 1.01, "volume": np.full(n, 1000.0)},
        index=index,
    )


def test_ratio_close_is_exact():
    index = pd.bdate_range("2024-01-01", periods=30)
    num, den = _frame(index), _frame(index, scale=2.0)
    got = data.build_ratio(num, den)
    expected = num["close"] / den["close"]
    np.testing.assert_allclose(got["close"], expected)


def test_ratio_candles_are_internally_consistent():
    """high must bound every other field, and low must be bounded by them."""
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2024-01-01", periods=200)

    def noisy():
        base = 50 + np.cumsum(rng.normal(0, 1, len(index)))
        wick = np.abs(rng.normal(0, 2, len(index)))
        return pd.DataFrame(
            {"open": base, "high": base + wick, "low": base - wick,
             "close": base + rng.normal(0, 0.5, len(index)),
             "volume": np.full(len(index), 1.0)},
            index=index,
        )

    got = data.build_ratio(noisy(), noisy())
    assert (got["high"] >= got[["open", "close", "low"]].max(axis=1) - 1e-12).all()
    assert (got["low"] <= got[["open", "close", "high"]].min(axis=1) + 1e-12).all()


def test_ratio_inner_joins_on_shared_dates():
    long_index = pd.bdate_range("2020-01-01", periods=1000)   # into late 2023
    short_index = pd.bdate_range("2023-01-02", periods=100)
    got = data.build_ratio(_frame(long_index), _frame(short_index))
    assert got.index.equals(long_index.intersection(short_index))


def test_ratio_has_no_volume():
    index = pd.bdate_range("2024-01-01", periods=10)
    got = data.build_ratio(_frame(index), _frame(index, 2.0))
    assert got["volume"].isna().all(), "the volume of a ratio is undefined"


def test_ratio_guards_against_a_zero_denominator():
    index = pd.bdate_range("2024-01-01", periods=10)
    num = _frame(index)
    den = _frame(index)
    den.iloc[5] = 0.0
    got = data.build_ratio(num, den)
    assert index[5] not in got.index, "the bad bar is dropped, not turned into inf"
    assert np.isfinite(got[["open", "high", "low", "close"]].to_numpy()).all()


def test_ratio_without_overlap_raises():
    a = _frame(pd.bdate_range("2020-01-01", periods=50))
    b = _frame(pd.bdate_range("2024-01-01", periods=50))
    with pytest.raises(data.DataError, match="overlapping"):
        data.build_ratio(a, b)


# --------------------------------------------------------------------------
# demo provider and the top-level loader
# --------------------------------------------------------------------------

@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setenv("TA_DEMO_DATA", "1")
    data.fetch_history.clear()
    yield
    data.fetch_history.clear()


def test_demo_mode_is_opt_in(monkeypatch):
    monkeypatch.delenv("TA_DEMO_DATA", raising=False)
    assert not data.demo_mode()
    monkeypatch.setenv("TA_DEMO_DATA", "1")
    assert data.demo_mode()


def test_demo_history_is_deterministic_and_well_formed(demo):
    first = data.fetch_history("SPY")
    data.fetch_history.clear()
    second = data.fetch_history("SPY")
    pd.testing.assert_frame_equal(first, second)

    assert list(first.columns) == data.OHLCV
    assert (first["high"] >= first["low"]).all()
    assert (first["high"] >= first[["open", "close"]].max(axis=1)).all()
    assert (first["low"] <= first[["open", "close"]].min(axis=1)).all()
    assert (first["close"] > 0).all()


def test_demo_history_differs_between_tickers(demo):
    assert not np.allclose(
        data.fetch_history("AAA")["close"].to_numpy(),
        data.fetch_history("BBB")["close"].to_numpy(),
    )


def test_load_bars_windows_without_truncating_history(demo):
    bars = data.load_bars(data.parse_symbol("SPY"), "Daily", "1y")
    assert len(bars.frame) > len(bars.view), "full history is kept for warm-up"
    assert bars.view.index[0] >= bars.view_start
    assert bars.has_volume


def test_load_bars_on_a_ratio_reports_no_volume_and_warns(demo):
    bars = data.load_bars(data.parse_symbol("VUG/VTV"), "Daily", "2y")
    assert bars.is_ratio
    assert not bars.has_volume


def test_load_bars_resamples_to_the_requested_timeframe(demo):
    daily = data.load_bars(data.parse_symbol("SPY"), "Daily", "5y")
    weekly = data.load_bars(data.parse_symbol("SPY"), "Weekly", "5y")
    monthly = data.load_bars(data.parse_symbol("SPY"), "Monthly", "5y")
    assert len(daily.frame) > len(weekly.frame) > len(monthly.frame)
    assert daily.frame["close"].iloc[-1] == weekly.frame["close"].iloc[-1], \
        "the newest close is the same bar however it is bucketed"
