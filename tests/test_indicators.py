"""Indicator correctness tests.

Three kinds of check, in decreasing order of how much they prove:

1.  **Hand-computed values.**  Small fixtures where the expected numbers are
    worked out on paper and written into the test as literals.
2.  **Independent re-implementations.**  A slow, obviously-correct loop written
    from the published formula, compared against the vectorised version.  For
    ADX this specifically verifies the claim in ``lib.indicators`` that Wilder's
    running-sum smoother and an RMA give identical DI values.
3.  **Invariants.**  Bounds, monotonicity, and structural relationships that
    must hold for any input.

``pandas-ta`` is used as an extra oracle where the two libraries agree by
convention, and skipped entirely when it is not installed (it needs Python
>= 3.12 and does not run under pandas 3 for every indicator).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib import indicators as ind

try:  # optional cross-check oracle
    import pandas_ta as pta  # type: ignore
except Exception:  # pragma: no cover - depends on the interpreter
    pta = None

needs_pta = pytest.mark.skipif(pta is None, reason="pandas-ta not installed")


def assert_close(actual, expected, tol=1e-9, skip=0):
    a = pd.Series(np.asarray(actual, dtype=float).ravel())
    b = pd.Series(np.asarray(expected, dtype=float).ravel())
    both = a.notna() & b.notna()
    both.iloc[:skip] = False
    assert both.sum() > 0, "no overlapping non-NaN values to compare"
    np.testing.assert_allclose(a[both], b[both], rtol=tol, atol=tol)


# --------------------------------------------------------------------------
# smoothing conventions
# --------------------------------------------------------------------------

def _naive_rma(values, length):
    """Wilder's average, written as the textbook recursion."""
    out = [np.nan] * len(values)
    seed = float(np.mean(values[:length]))
    out[length - 1] = seed
    prev = seed
    for i in range(length, len(values)):
        prev = prev + (values[i] - prev) / length
        out[i] = prev
    return out


def test_rma_matches_textbook_recursion(ohlcv):
    close = ohlcv["close"]
    assert_close(ind.rma(close, 14), _naive_rma(close.to_numpy(), 14))


def test_rma_seed_is_the_simple_average(ohlcv):
    close = ohlcv["close"]
    got = ind.rma(close, 10)
    assert got.iloc[:9].isna().all(), "warm-up must be NaN"
    assert got.iloc[9] == pytest.approx(close.iloc[:10].mean())


def test_ema_is_sma_seeded(ohlcv):
    close = ohlcv["close"]
    got = ind.ema(close, 20)
    assert got.iloc[:19].isna().all()
    assert got.iloc[19] == pytest.approx(close.iloc[:20].mean())
    alpha = 2.0 / 21.0
    expected = got.iloc[19] + alpha * (close.iloc[20] - got.iloc[19])
    assert got.iloc[20] == pytest.approx(expected)


def test_sma_is_a_plain_rolling_mean(ohlcv):
    assert_close(ind.sma(ohlcv["close"], 20), ohlcv["close"].rolling(20).mean())


# --------------------------------------------------------------------------
# true range / ATR
# --------------------------------------------------------------------------

def test_true_range_hand_computed():
    high = pd.Series([10.0, 12.0, 11.0])
    low = pd.Series([9.0, 11.5, 8.0])
    close = pd.Series([9.5, 11.8, 8.5])
    # bar 0: no previous close -> high - low = 1.0
    # bar 1: max(0.5, |12-9.5|=2.5, |11.5-9.5|=2.0) = 2.5
    # bar 2: max(3.0, |11-11.8|=0.8, |8-11.8|=3.8) = 3.8
    assert_close(ind.true_range(high, low, close), [1.0, 2.5, 3.8])


def test_atr_is_rma_of_true_range(ohlcv):
    tr = ind.true_range(ohlcv["high"], ohlcv["low"], ohlcv["close"])
    assert_close(ind.atr(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14),
                 _naive_rma(tr.to_numpy(), 14))


# --------------------------------------------------------------------------
# ADX -- Wilder's running-sum smoother vs the RMA form we ship
# --------------------------------------------------------------------------

def _wilder_adx(high, low, close, length):
    """Wilder's original accumulation, written out longhand.

    Wilder smooths with a running sum: ``S_t = S_{t-1} - S_{t-1}/N + x_t``,
    seeded with the sum of the first N values.  That is RMA scaled by N, and
    the scale cancels in the +DI / -DI ratios -- which is exactly the claim
    lib/indicators.py makes, so this test is what verifies it.

    Written as an independent formulation (running sums, explicit loops) rather
    than reusing the shipped code path.  Note the two different start indices:
    True Range is defined on bar 0 as high - low, directional movement is not
    defined there at all.
    """
    h, l, c = (np.asarray(x, dtype=float) for x in (high, low, close))
    n = len(h)
    tr = np.zeros(n)
    pdm = np.full(n, np.nan)
    ndm = np.full(n, np.nan)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        ndm[i] = dn if (dn > up and dn > 0) else 0.0

    def running_sum(x, first):
        """Wilder's smoother as a running sum, seeded at `first`."""
        out = np.full(n, np.nan)
        total = float(x[first:first + length].sum())
        out[first + length - 1] = total
        for i in range(first + length, n):
            total = total - total / length + x[i]
            out[i] = total
        return out

    tr_s = running_sum(tr, 0)
    pdm_s = running_sum(pdm, 1)
    ndm_s = running_sum(ndm, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        plus = 100.0 * pdm_s / tr_s
        minus = 100.0 * ndm_s / tr_s
        dx = 100.0 * np.abs(plus - minus) / (plus + minus)

    adx = np.full(n, np.nan)
    first_dx = length                      # DI needs the DM seed at bar `length`
    seed_at = first_dx + length - 1
    if seed_at < n:
        adx[seed_at] = float(np.mean(dx[first_dx:seed_at + 1]))
        for i in range(seed_at + 1, n):
            adx[i] = adx[i - 1] + (dx[i] - adx[i - 1]) / length
    return plus, minus, adx


def test_adx_matches_wilders_running_sum(ohlcv):
    got = ind.adx(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14)
    plus, minus, adx = _wilder_adx(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14)
    assert_close(got["plus_di"], plus)
    assert_close(got["minus_di"], minus)
    assert_close(got["adx"], adx)


def test_adx_components_are_bounded_and_directional(ohlcv):
    got = ind.adx(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14).dropna()
    for column in ("adx", "plus_di", "minus_di"):
        assert got[column].between(0, 100).all(), f"{column} left [0, 100]"

    # Bars 0-150 of the fixture trend up; +DI should dominate there on average.
    early = got.iloc[:120]
    assert early["plus_di"].mean() > early["minus_di"].mean()


def test_adx_is_direction_blind():
    """A mirrored series must give the same ADX with +DI and -DI swapped."""
    rng = np.random.default_rng(5)
    close = pd.Series(100 + np.cumsum(rng.normal(0.05, 1.0, 200)))
    high, low = close + 0.8, close - 0.8

    up = ind.adx(high, low, close, 14)
    # Reflect around zero: highs and lows swap roles as well as sign.
    down = ind.adx(-low, -high, -close, 14)

    assert_close(up["adx"], down["adx"])
    assert_close(up["plus_di"], down["minus_di"])


# --------------------------------------------------------------------------
# Parabolic SAR
# --------------------------------------------------------------------------

def test_psar_hand_computed_on_a_clean_uptrend():
    """Four rising bars, worked through Wilder's recursion by hand.

    Seed: bar 1's -DM is negative, so the trend starts rising with
    SAR = low[0] = 9, EP = high[0] = 10, AF = 0.02.
      bar 1: 9 + 0.02(10-9) = 9.02 -> EP=11, AF=0.04 -> clamped to low[0]=9
      bar 2: 9 + 0.04(11-9) = 9.08 -> EP=12, AF=0.06 -> clamped to low[0]=9
      bar 3: 9 + 0.06(12-9) = 9.18 -> EP=13, AF=0.08 -> clamp min(9.18,11,10)
    """
    high = pd.Series([10.0, 11.0, 12.0, 13.0])
    low = pd.Series([9.0, 10.0, 11.0, 12.0])
    got = ind.psar(high, low, step=0.02, max_step=0.2)

    assert np.isnan(got["psar"].iloc[0])
    assert_close(got["psar"].iloc[1:], [9.0, 9.0, 9.18])
    assert_close(got["af"].iloc[1:], [0.04, 0.06, 0.08])
    assert got["reversal"].sum() == 0, "a clean uptrend must not flip"
    assert got["short"].isna().all(), "no short dots in an uptrend"


def test_psar_never_flips_in_a_monotone_trend():
    n = 60
    high = pd.Series(np.linspace(10, 40, n))
    low = high - 1.0
    got = ind.psar(high, low)
    assert got["reversal"].sum() == 0
    dots = got["psar"].dropna()
    assert (dots <= low.reindex(dots.index)).all(), "SAR must stay below price"


def test_psar_flips_once_on_a_v_reversal():
    up = np.linspace(10, 40, 40)
    down = np.linspace(40, 10, 40)
    high = pd.Series(np.concatenate([up, down]))
    low = high - 1.0
    got = ind.psar(high, low)
    assert got["reversal"].sum() == 1
    # After the turn the dots must sit above price.
    flip_at = int(np.argmax(got["reversal"].to_numpy() > 0))
    tail = got["short"].iloc[flip_at + 1:].dropna()
    assert (tail >= high.reindex(tail.index)).all()


def test_psar_acceleration_factor_is_capped(ohlcv):
    got = ind.psar(ohlcv["high"], ohlcv["low"], step=0.02, max_step=0.2)
    af = got["af"].dropna()
    assert af.max() <= 0.2 + 1e-12
    assert af.min() >= 0.02 - 1e-12


def test_psar_respects_the_two_bar_clamp(ohlcv):
    """Wilder: the SAR may never sit inside the previous two bars' range."""
    got = ind.psar(ohlcv["high"], ohlcv["low"])
    high, low = ohlcv["high"].to_numpy(), ohlcv["low"].to_numpy()
    sar = got["psar"].to_numpy()
    rising = got["long"].notna().to_numpy()
    reversal = got["reversal"].to_numpy() > 0

    for i in range(2, len(sar)):
        if np.isnan(sar[i]) or reversal[i]:
            continue  # on a flip the SAR is set to the extreme point by design
        if rising[i]:
            assert sar[i] <= min(low[i - 1], low[i - 2]) + 1e-9
        else:
            assert sar[i] >= max(high[i - 1], high[i - 2]) - 1e-9


# --------------------------------------------------------------------------
# Supertrend
# --------------------------------------------------------------------------

def test_supertrend_direction_is_binary_and_band_follows_it(ohlcv):
    got = ind.supertrend(ohlcv["high"], ohlcv["low"], ohlcv["close"], 10, 3.0)
    assert set(np.unique(got["direction"])) <= {-1.0, 1.0}

    active = got.dropna(subset=["supertrend"])
    up = active[active["direction"] > 0]
    down = active[active["direction"] < 0]
    assert (up["supertrend"] == up["long"]).all()
    assert (down["supertrend"] == down["short"]).all()
    assert up["short"].isna().all() and down["long"].isna().all()


def test_supertrend_band_ratchets_while_direction_holds(ohlcv):
    got = ind.supertrend(ohlcv["high"], ohlcv["low"], ohlcv["close"], 10, 3.0)
    direction = got["direction"].to_numpy()
    lower, upper = got["lower"].to_numpy(), got["upper"].to_numpy()

    for i in range(1, len(direction)):
        if np.isnan(lower[i]) or np.isnan(lower[i - 1]) or direction[i] != direction[i - 1]:
            continue
        if direction[i] > 0:
            assert lower[i] >= lower[i - 1] - 1e-9, "up-trend band must not loosen"
        else:
            assert upper[i] <= upper[i - 1] + 1e-9, "down-trend band must not loosen"


def test_supertrend_flips_only_when_close_breaks_the_opposite_band(ohlcv):
    got = ind.supertrend(ohlcv["high"], ohlcv["low"], ohlcv["close"], 10, 3.0)
    close = ohlcv["close"].to_numpy()
    direction = got["direction"].to_numpy()
    lower, upper = got["lower"].to_numpy(), got["upper"].to_numpy()

    for i in range(1, len(direction)):
        if np.isnan(upper[i - 1]) or direction[i] == direction[i - 1]:
            continue
        if direction[i] > 0:
            assert close[i] > upper[i - 1]
        else:
            assert close[i] < lower[i - 1]


def test_supertrend_holds_direction_through_a_sustained_trend():
    n = 120
    close = pd.Series(np.linspace(50, 150, n))
    high, low = close + 0.5, close - 0.5
    got = ind.supertrend(high, low, close, 10, 3.0)
    settled = got["direction"].iloc[20:]
    assert (settled == 1.0).all(), "a straight-line advance must not whipsaw"


# --------------------------------------------------------------------------
# Ichimoku
# --------------------------------------------------------------------------

def test_ichimoku_lines_are_range_midpoints(ohlcv):
    high, low, close = ohlcv["high"], ohlcv["low"], ohlcv["close"]
    got = ind.ichimoku(high, low, close)

    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    assert_close(got["tenkan"].iloc[:len(close)], tenkan)
    assert_close(got["kijun"].iloc[:len(close)], kijun)


def test_ichimoku_spans_are_shifted_forward_and_chikou_back(ohlcv):
    high, low, close = ohlcv["high"], ohlcv["low"], ohlcv["close"]
    displacement = 26
    shift = displacement - 1  # "26 periods ahead, inclusive of the current bar"
    got = ind.ichimoku(high, low, close, displacement=displacement)

    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a = (tenkan + kijun) / 2
    span_b = (high.rolling(52).max() + low.rolling(52).min()) / 2

    # The value plotted at bar i was computed from data at bar i - shift.
    assert_close(got["senkou_a"].iloc[shift:len(close)], span_a.iloc[:len(close) - shift])
    assert_close(got["senkou_b"].iloc[shift:len(close)], span_b.iloc[:len(close) - shift])
    # Chikou at bar i is the close from bar i + shift.
    assert_close(got["chikou"].iloc[:len(close) - shift], close.iloc[shift:])
    assert got["chikou"].iloc[len(close) - shift:].isna().all()


def test_ichimoku_projects_the_cloud_onto_future_dates(ohlcv):
    high, low, close = ohlcv["high"], ohlcv["low"], ohlcv["close"]
    future = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=26)
    got = ind.ichimoku(high, low, close, future_index=future)

    assert len(got) == len(close) + 26
    projected = got.loc[future]
    assert projected["senkou_a"].notna().any(), "cloud must extend past the last bar"
    assert projected["senkou_b"].notna().any()
    # Only the two forward spans live out there.
    assert projected["tenkan"].isna().all()
    assert projected["chikou"].isna().all()


def test_ichimoku_without_future_index_stays_on_the_price_index(ohlcv):
    got = ind.ichimoku(ohlcv["high"], ohlcv["low"], ohlcv["close"])
    assert got.index.equals(ohlcv.index)


# --------------------------------------------------------------------------
# anchored VWAP
# --------------------------------------------------------------------------

def test_anchored_vwap_matches_the_cumulative_weighted_mean(ohlcv):
    anchor = ohlcv.index[100]
    got = ind.anchored_vwap(ohlcv["high"], ohlcv["low"], ohlcv["close"],
                            ohlcv["volume"], anchor)

    window = ohlcv.loc[anchor:]
    typical = (window["high"] + window["low"] + window["close"]) / 3
    expected = (typical * window["volume"]).cumsum() / window["volume"].cumsum()
    assert_close(got.loc[anchor:], expected)


def test_anchored_vwap_is_nan_before_the_anchor(ohlcv):
    anchor = ohlcv.index[100]
    got = ind.anchored_vwap(ohlcv["high"], ohlcv["low"], ohlcv["close"],
                            ohlcv["volume"], anchor)
    assert got.loc[:anchor].iloc[:-1].isna().all()
    assert got.loc[anchor:].notna().all()


def test_anchored_vwap_first_bar_is_that_bars_typical_price(ohlcv):
    anchor = ohlcv.index[50]
    got = ind.anchored_vwap(ohlcv["high"], ohlcv["low"], ohlcv["close"],
                            ohlcv["volume"], anchor)
    bar = ohlcv.loc[anchor]
    assert got.loc[anchor] == pytest.approx((bar["high"] + bar["low"] + bar["close"]) / 3)


def test_anchored_vwap_with_flat_volume_is_a_running_mean(ohlcv):
    """With equal volume every bar, VWAP degenerates to the cumulative average."""
    volume = pd.Series(1.0, index=ohlcv.index)
    anchor = ohlcv.index[10]
    got = ind.anchored_vwap(ohlcv["high"], ohlcv["low"], ohlcv["close"], volume, anchor)

    window = ohlcv.loc[anchor:]
    typical = (window["high"] + window["low"] + window["close"]) / 3
    assert_close(got.loc[anchor:], typical.expanding().mean())


def test_anchored_vwap_defaults_to_the_whole_series(ohlcv):
    got = ind.anchored_vwap(ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv["volume"])
    assert got.notna().all()


# --------------------------------------------------------------------------
# oscillators and bands
# --------------------------------------------------------------------------

def test_rsi_is_bounded_and_saturates(ohlcv):
    got = ind.rsi(ohlcv["close"], 14).dropna()
    assert got.between(0, 100).all()

    rising = pd.Series(np.linspace(10, 50, 60))
    assert ind.rsi(rising, 14).dropna().eq(100.0).all(), "no down bars -> RSI 100"


def test_rsi_hand_computed_first_value():
    """First RSI value is Wilder's seed: mean gain / mean loss over N bars."""
    close = pd.Series([10, 11, 10.5, 11.5, 11.0, 12.0])
    got = ind.rsi(close, 5)
    delta = close.diff().iloc[1:6]
    avg_gain = delta.clip(lower=0).sum() / 5
    avg_loss = (-delta).clip(lower=0).sum() / 5
    expected = 100 - 100 / (1 + avg_gain / avg_loss)
    assert got.iloc[5] == pytest.approx(expected)
    assert got.iloc[:5].isna().all()


def test_macd_components_are_consistent(ohlcv):
    got = ind.macd(ohlcv["close"], 12, 26, 9)
    assert_close(got["macd"], ind.ema(ohlcv["close"], 12) - ind.ema(ohlcv["close"], 26))
    assert_close(got["histogram"], got["macd"] - got["signal"])


def test_bollinger_uses_population_stddev(ohlcv):
    got = ind.bollinger(ohlcv["close"], 20, 2.0)
    dev = ohlcv["close"].rolling(20).std(ddof=0)
    assert_close(got["upper"], got["mid"] + 2.0 * dev)
    assert_close(got["lower"], got["mid"] - 2.0 * dev)
    # ddof=1 would be measurably different -- guard against a silent switch.
    assert not np.allclose(
        got["upper"].dropna(),
        (got["mid"] + 2.0 * ohlcv["close"].rolling(20).std(ddof=1)).dropna(),
    )


def test_bollinger_percent_b_locates_price_in_the_band(ohlcv):
    got = ind.bollinger(ohlcv["close"], 20, 2.0).dropna()
    at_upper = (got["percent_b"] - 1.0).abs() < 1e-9
    assert np.allclose(got.loc[at_upper, "upper"], ohlcv["close"].reindex(got.index)[at_upper])


def test_bollinger_squeeze_flags_the_narrowest_bandwidth():
    bandwidth = pd.Series([0.5] * 40 + [0.05] + [0.4] * 20)
    squeeze = ind.bollinger_squeeze(bandwidth, lookback=30)
    assert bool(squeeze.iloc[40]), "the minimum must be flagged"
    assert not bool(squeeze.iloc[45])


def test_stochastic_is_bounded_and_locates_the_close(ohlcv):
    got = ind.stochastic(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14, 3, 3).dropna()
    assert got["raw_k"].between(0, 100).all()
    assert got["k"].between(0, 100).all()

    # Close at the period high -> raw %K = 100.
    high = pd.Series([10.0] * 20)
    low = pd.Series([5.0] * 20)
    close = pd.Series([10.0] * 20)
    assert ind.stochastic(high, low, close, 14, 1, 1)["raw_k"].dropna().eq(100).all()


def test_williams_r_is_raw_stochastic_shifted(ohlcv):
    """%R and raw %K are the same measurement -- the reference page says so."""
    wr = ind.williams_r(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14)
    raw_k = ind.stochastic(ohlcv["high"], ohlcv["low"], ohlcv["close"], 14, 1, 1)["raw_k"]
    assert_close(wr, raw_k - 100.0)
    assert wr.dropna().between(-100, 0).all()


def test_keltner_is_ema_plus_atr(ohlcv):
    got = ind.keltner(ohlcv["high"], ohlcv["low"], ohlcv["close"], 20, 10, 2.0)
    mid = ind.ema(ohlcv["close"], 20)
    band = 2.0 * ind.atr(ohlcv["high"], ohlcv["low"], ohlcv["close"], 10)
    assert_close(got["mid"], mid)
    assert_close(got["upper"], mid + band)
    assert_close(got["lower"], mid - band)


def test_obv_signs_volume_by_the_close_change():
    close = pd.Series([10.0, 11.0, 11.0, 10.0])
    volume = pd.Series([100.0, 200.0, 300.0, 400.0])
    # bar 0 has no previous close -> contributes 0; flat close contributes 0.
    assert_close(ind.obv(close, volume), [0.0, 200.0, 200.0, -200.0])


# --------------------------------------------------------------------------
# division-by-zero guards
# --------------------------------------------------------------------------

def test_flat_series_never_produce_infinities():
    """A perfectly flat bar has a zero range; nothing may return inf."""
    flat = pd.Series([50.0] * 60)
    frames = [
        ind.bollinger(flat, 20, 2.0),
        ind.stochastic(flat, flat, flat, 14, 3, 3),
        ind.adx(flat, flat, flat, 14),
        pd.DataFrame({"r": ind.williams_r(flat, flat, flat, 14)}),
        pd.DataFrame({"r": ind.rsi(flat, 14)}),
    ]
    for frame in frames:
        assert np.isfinite(frame.to_numpy(dtype=float)[~np.isnan(frame.to_numpy(dtype=float))]).all()


def test_indicators_survive_a_series_shorter_than_their_period():
    short = pd.Series([1.0, 2.0, 3.0])
    assert ind.sma(short, 20).isna().all()
    assert ind.ema(short, 20).isna().all()
    assert ind.rma(short, 20).isna().all()
    assert ind.rsi(short, 20).isna().all()
    assert len(ind.psar(short, short - 0.5)) == 3
    assert len(ind.supertrend(short, short - 0.5, short, 10, 3.0)) == 3


def test_psar_handles_a_single_bar():
    one = pd.Series([10.0])
    got = ind.psar(one, one - 1)
    assert len(got) == 1 and got["psar"].isna().all()


# --------------------------------------------------------------------------
# optional pandas-ta cross-check
# --------------------------------------------------------------------------

@needs_pta
@pytest.mark.parametrize("name", ["sma", "ema", "macd", "atr", "stoch", "willr",
                                  "obv", "ichimoku", "bbands"])
def test_agrees_with_pandas_ta(ohlcv, name):
    """Where conventions match, values must be identical to pandas-ta.

    Not covered here, with reasons documented in lib/indicators.py:
      * rsi / adx  -- pandas-ta seeds Wilder smoothing from bar 0 rather than
        with an SMA, so its values converge to ours rather than matching.
      * psar       -- pandas-ta clamps against one prior bar, Wilder and TA-Lib
        use two.
      * supertrend -- raises under pandas 3.
    """
    high, low, close, volume = (ohlcv[c] for c in ("high", "low", "close", "volume"))
    if name == "sma":
        assert_close(ind.sma(close, 20), pta.sma(close, 20), tol=1e-8)
    elif name == "ema":
        assert_close(ind.ema(close, 20), pta.ema(close, 20), tol=1e-8)
    elif name == "macd":
        theirs = pta.macd(close, 12, 26, 9)
        assert_close(ind.macd(close)["macd"], theirs.iloc[:, 0], tol=1e-8)
        assert_close(ind.macd(close)["signal"], theirs.iloc[:, 2], tol=1e-8)
    elif name == "atr":
        assert_close(ind.atr(high, low, close, 14), pta.atr(high, low, close, 14), tol=1e-8)
    elif name == "stoch":
        theirs = pta.stoch(high, low, close, 14, 3, 3)
        assert_close(ind.stochastic(high, low, close)["k"], theirs.iloc[:, 0], tol=1e-8)
    elif name == "willr":
        assert_close(ind.williams_r(high, low, close, 14),
                     pta.willr(high, low, close, 14), tol=1e-8)
    elif name == "obv":
        assert_close(ind.obv(close, volume), pta.obv(close, volume), tol=1e-8)
    elif name == "bbands":
        theirs = pta.bbands(close, 20, 2.0, ddof=0)
        assert_close(ind.bollinger(close, 20, 2.0)["upper"], theirs.iloc[:, 2], tol=1e-8)
    elif name == "ichimoku":
        visible = pta.ichimoku(high, low, close)[0]
        ours = ind.ichimoku(high, low, close)
        for mine, theirs_col in [("tenkan", "ITS_9"), ("kijun", "IKS_26"),
                                 ("senkou_a", "ISA_9"), ("senkou_b", "ISB_26"),
                                 ("chikou", "ICS_26")]:
            assert_close(ours[mine], visible[theirs_col], tol=1e-8)
