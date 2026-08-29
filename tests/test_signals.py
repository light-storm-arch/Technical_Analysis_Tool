"""Signal detection, and the registry/spec plumbing the detectors depend on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib import registry as reg
from lib import signals as sig
from lib.data import Bars, Symbol, load_bars, parse_symbol


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.setenv("TA_DEMO_DATA", "1")
    yield


@pytest.fixture
def bars(demo) -> Bars:
    return load_bars(parse_symbol("SPY"), "Daily", "5y")


def _bars_from(frame: pd.DataFrame) -> Bars:
    return Bars(symbol=Symbol("TEST"), timeframe="Daily", frame=frame,
                view_start=frame.index[0])


# --------------------------------------------------------------------------
# crossing primitives
# --------------------------------------------------------------------------

def test_cross_above_fires_once_on_the_crossing_bar():
    a = pd.Series([1.0, 2.0, 3.0, 4.0, 3.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0])
    got = sig.cross_above(a, b)
    assert got.tolist() == [False, False, True, False, False]


def test_cross_above_treats_equality_as_not_yet_crossed():
    """a == b then a > b is one crossing, not two."""
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([2.0, 2.0, 2.0])
    assert sig.cross_above(a, b).tolist() == [False, False, True]


def test_cross_below_is_the_mirror_image():
    a = pd.Series([3.0, 2.5, 1.0])
    b = pd.Series([2.0, 2.0, 2.0])
    assert sig.cross_below(a, b).tolist() == [False, False, True]


def test_crossing_never_fires_out_of_a_nan_warmup():
    a = pd.Series([np.nan, np.nan, 3.0, 4.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0])
    got = sig.cross_above(a, b)
    assert not got.iloc[:3].any(), "the first real value is not a crossing"


def test_crossing_accepts_a_scalar_threshold():
    series = pd.Series([-1.0, -0.5, 0.5, 1.0])
    assert sig.cross_above(series, 0.0).tolist() == [False, False, True, False]


# --------------------------------------------------------------------------
# moving-average crosses
# --------------------------------------------------------------------------

def _ma_cross_frame() -> pd.DataFrame:
    """Up, down, up -- so a fast MA crosses a slow one down and then back up.

    The first leg matters: it puts the fast average above the slow one *before*
    the slow one finishes warming up, so the fall produces a genuine crossing
    rather than the two lines simply appearing already in the new order.
    """
    index = pd.bdate_range("2021-01-04", periods=450)
    close = np.concatenate([
        np.linspace(100, 200, 150),
        np.linspace(200, 80, 150),
        np.linspace(80, 220, 150),
    ])
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1,
         "close": close, "volume": np.full(len(close), 1000.0)},
        index=index,
    )


def test_golden_and_death_cross_are_detected_in_the_right_order():
    bars = _bars_from(_ma_cross_frame())
    specs = [reg.new_spec("sma", 0, {"length": 20}), reg.new_spec("sma", 1, {"length": 100})]
    results = reg.compute_all(bars, specs)

    events = sig.detect(bars, results, {}, enabled={"ma_cross"})
    labels = events["label"].tolist()
    assert "Death cross" in labels and "Golden cross" in labels
    death = events[events["label"] == "Death cross"]["date"].iloc[0]
    golden = events[events["label"] == "Golden cross"]["date"].iloc[0]
    assert death < golden, "the series falls first, so the death cross comes first"


def test_ma_cross_defaults_to_the_shortest_and_longest_pair():
    """The canonical 5 / 50 / 200 setup must pair 5 against 200 unaided."""
    bars = _bars_from(_ma_cross_frame())
    specs = [reg.new_spec("sma", i, {"length": n}) for i, n in enumerate((5, 50, 200))]
    results = reg.compute_all(bars, specs)

    pair = sig._ma_pair(results, None, None)
    assert pair is not None
    assert {pair[0].params["length"], pair[1].params["length"]} == {5, 200}


def test_ma_cross_honours_an_explicit_pair():
    bars = _bars_from(_ma_cross_frame())
    specs = [reg.new_spec("sma", i, {"length": n}) for i, n in enumerate((5, 50, 200))]
    results = reg.compute_all(bars, specs)
    ids = {r.params["length"]: r.spec_id for r in results}

    pair = sig._ma_pair(results, ids[5], ids[50])
    assert {pair[0].params["length"], pair[1].params["length"]} == {5, 50}


def test_ma_cross_needs_two_moving_averages():
    bars = _bars_from(_ma_cross_frame())
    results = reg.compute_all(bars, [reg.new_spec("sma", 0, {"length": 20})])
    assert sig._ma_pair(results, None, None) is None
    assert sig.detect(bars, results, {}, enabled={"ma_cross"}).empty


# --------------------------------------------------------------------------
# oscillator detectors
# --------------------------------------------------------------------------

def test_macd_zero_and_signal_crosses_are_reported_separately(bars):
    results = reg.compute_all(bars, [reg.new_spec("macd", 0)])
    events = sig.detect(bars, results, {})
    kinds = set(events["type"])
    assert {"macd_cross", "macd_zero"} <= kinds

    macd_line = results[0].data["macd"]
    for date in events[events["type"] == "macd_zero"]["date"]:
        position = macd_line.index.get_loc(date)
        assert np.sign(macd_line.iloc[position]) != np.sign(macd_line.iloc[position - 1])


def test_rsi_zone_events_land_on_the_right_side_of_the_thresholds(bars):
    spec = reg.new_spec("rsi", 0)
    results = reg.compute_all(bars, [spec])
    rsi = results[0].data["rsi"]
    events = sig.detect(bars, results, {}, enabled={"rsi_zone"})
    assert not events.empty

    for _, row in events.iterrows():
        value = rsi.loc[row["date"]]
        if row["direction"] == "bear":
            assert value > spec["params"]["overbought"]
        else:
            assert value < spec["params"]["oversold"]


def test_stochastic_crosses_only_count_inside_a_zone(bars):
    spec = reg.new_spec("stoch", 0)
    results = reg.compute_all(bars, [spec])
    frame = results[0].data
    events = sig.detect(bars, results, {}, enabled={"stoch_cross"})

    for _, row in events.iterrows():
        k = frame["k"].loc[row["date"]]
        if row["direction"] == "bull":
            assert k <= spec["params"]["oversold"]
        else:
            assert k >= spec["params"]["overbought"]


def test_bollinger_break_requires_a_close_outside_the_band(bars):
    results = reg.compute_all(bars, [reg.new_spec("bbands", 0)])
    frame = results[0].data
    events = sig.detect(bars, results, {}, enabled={"bb_break"})
    assert not events.empty

    for _, row in events.iterrows():
        close = bars.frame["close"].loc[row["date"]]
        if row["side"] == "above":
            assert close > frame["upper"].loc[row["date"]]
        else:
            assert close < frame["lower"].loc[row["date"]]


def test_bollinger_squeeze_marks_onset_only(bars):
    results = reg.compute_all(bars, [reg.new_spec("bbands", 0)])
    squeeze = results[0].data["squeeze"] > 0
    events = sig.detect(bars, results, {}, enabled={"bb_squeeze"})

    for date in events["date"]:
        position = squeeze.index.get_loc(date)
        assert squeeze.iloc[position]
        assert not squeeze.iloc[position - 1], "only the first bar of a squeeze fires"


def test_adx_onset_requires_a_rising_adx_through_the_threshold(bars):
    spec = reg.new_spec("adx", 0)
    results = reg.compute_all(bars, [spec])
    adx = results[0].data["adx"]
    events = sig.detect(bars, results, {}, enabled={"adx_trend"})

    for date in events["date"]:
        position = adx.index.get_loc(date)
        assert adx.iloc[position] > spec["params"]["threshold"]
        assert adx.iloc[position] > adx.iloc[position - 1], "must be rising"


def test_psar_and_supertrend_flips_align_with_the_indicator_state(bars):
    results = reg.compute_all(bars, [reg.new_spec("psar", 0), reg.new_spec("supertrend", 1)])
    by_key = {r.key: r for r in results}

    psar_events = sig.detect(bars, results, {}, enabled={"psar_flip"})
    for date in psar_events["date"]:
        assert by_key["psar"].data["reversal"].loc[date] > 0

    direction = by_key["supertrend"].data["direction"]
    st_events = sig.detect(bars, results, {}, enabled={"supertrend_flip"})
    for date in st_events["date"]:
        position = direction.index.get_loc(date)
        assert direction.iloc[position] != direction.iloc[position - 1]


def test_supertrend_seed_bar_is_not_reported_as_a_flip():
    frame = _ma_cross_frame()
    bars = _bars_from(frame)
    results = reg.compute_all(bars, [reg.new_spec("supertrend", 0)])
    events = sig.detect(bars, results, {}, enabled={"supertrend_flip"})
    assert frame.index[0] not in set(events["date"]), "bar 0 is a seed, not a flip"


def test_williams_zone_events_respect_their_thresholds(bars):
    spec = reg.new_spec("willr", 0)
    results = reg.compute_all(bars, [spec])
    wr = results[0].data["willr"]
    events = sig.detect(bars, results, {}, enabled={"willr_zone"})

    for _, row in events.iterrows():
        value = wr.loc[row["date"]]
        if row["direction"] == "bear":
            assert value > spec["params"]["overbought"]
        else:
            assert value < spec["params"]["oversold"]


# --------------------------------------------------------------------------
# detect() plumbing
# --------------------------------------------------------------------------

def test_detect_clips_to_the_view_but_judges_against_earlier_bars(demo):
    full = load_bars(parse_symbol("SPY"), "Daily", "max")
    windowed = load_bars(parse_symbol("SPY"), "Daily", "1y")
    specs = [reg.new_spec("macd", 0)]

    all_events = sig.detect(full, reg.compute_all(full, specs), {})
    view_events = sig.detect(windowed, reg.compute_all(windowed, specs), {})

    assert (view_events["date"] >= windowed.view_start).all()
    recent = all_events[all_events["date"] >= windowed.view_start]
    assert len(recent) == len(view_events), \
        "windowing must not change which signals fire, only which are shown"


def test_detect_filters_by_enabled_type(bars):
    results = reg.compute_all(bars, [reg.new_spec("rsi", 0), reg.new_spec("macd", 1)])
    only_rsi = sig.detect(bars, results, {}, enabled={"rsi_zone"})
    assert set(only_rsi["type"]) == {"rsi_zone"}
    assert sig.detect(bars, results, {}, enabled=set()).empty


def test_detect_returns_an_empty_frame_with_no_indicators(bars):
    events = sig.detect(bars, [], {})
    assert events.empty and list(events.columns) == sig.COLUMNS


def test_available_types_tracks_what_is_on_the_chart(bars):
    assert sig.available_types([]) == []

    results = reg.compute_all(bars, [reg.new_spec("rsi", 0)])
    keys = {t.key for t in sig.available_types(results)}
    assert keys == {"rsi_zone"}

    results = reg.compute_all(
        bars, [reg.new_spec("sma", 0, {"length": 20}), reg.new_spec("sma", 1, {"length": 50})]
    )
    assert {t.key for t in sig.available_types(results)} == {"ma_cross"}


def test_every_signal_type_has_a_marker_symbol():
    assert set(sig.SIGNAL_TYPES) <= set(sig.MARKER_SYMBOLS)


# --------------------------------------------------------------------------
# marker placement
# --------------------------------------------------------------------------

def test_markers_sit_outside_the_bar_on_the_right_side(bars):
    results = reg.compute_all(bars, [reg.new_spec(k, i) for i, k in enumerate(reg.DEFINITIONS)])
    events = sig.place_markers(sig.detect(bars, results, {}), bars)
    assert not events.empty
    assert events["y"].notna().all()

    for _, row in events.iterrows():
        bar = bars.frame.loc[row["date"]]
        if row["side"] == "above":
            assert row["y"] > bar["high"]
        else:
            assert row["y"] < bar["low"]


def test_markers_on_the_same_bar_and_side_are_stacked(bars):
    results = reg.compute_all(bars, [reg.new_spec(k, i) for i, k in enumerate(reg.DEFINITIONS)])
    events = sig.place_markers(sig.detect(bars, results, {}), bars)

    crowded = events.groupby(["date", "side"]).filter(lambda g: len(g) > 1)
    for _, group in crowded.groupby(["date", "side"]):
        assert group["y"].nunique() == len(group), "overlapping markers must be offset"


def test_place_markers_on_an_empty_frame(bars):
    empty = pd.DataFrame(columns=sig.COLUMNS)
    got = sig.place_markers(empty, bars)
    assert got.empty and "y" in got.columns


# --------------------------------------------------------------------------
# registry plumbing
# --------------------------------------------------------------------------

def test_every_indicator_computes_on_a_ratio_or_is_explicitly_disabled(demo):
    ratio = load_bars(parse_symbol("VUG/VTV"), "Daily", "2y")
    allowed = set(reg.available_keys(ratio))
    assert allowed == {k for k, d in reg.DEFINITIONS.items() if not d.needs_volume}
    assert {"avwap", "obv", "volume"} & allowed == set()

    results = reg.compute_all(
        ratio, [reg.new_spec(k, i) for i, k in enumerate(reg.DEFINITIONS)]
    )
    assert {r.key for r in results} == allowed, "every non-volume indicator must run"


def test_multiple_instances_of_one_indicator_coexist(bars):
    specs = [reg.new_spec("sma", i, {"length": n}) for i, n in enumerate((5, 50, 200))]
    results = reg.compute_all(bars, specs)
    assert len({r.spec_id for r in results}) == 3
    assert [r.label for r in results] == ["SMA 5", "SMA 50", "SMA 200"]
    # Different periods must give different lines.
    values = [r.data.iloc[-1, 0] for r in results]
    assert len(set(np.round(values, 6))) == 3


def test_hidden_specs_are_not_computed(bars):
    spec = reg.new_spec("rsi", 0)
    spec["visible"] = False
    assert reg.compute_all(bars, [spec]) == []


def test_new_spec_uses_the_documented_defaults():
    for key, definition in reg.DEFINITIONS.items():
        spec = reg.new_spec(key, 0)
        assert spec["params"] == definition.defaults()
        assert spec["visible"] is True and spec["color"].startswith("#")


def test_subplot_indicators_declare_a_pane_and_overlays_do_not():
    for key, definition in reg.DEFINITIONS.items():
        if definition.is_overlay:
            assert definition.pane == "price"
        else:
            assert definition.pane != "price" and definition.pane_label
