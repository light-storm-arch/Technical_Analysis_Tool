"""Charts page -- the main technical-analysis view.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from lib import signals as sig
from lib import state as store
from lib.charting import build_figure, modebar_config
from lib.data import (
    DataError,
    LOOKBACKS,
    TIMEFRAMES,
    demo_mode,
    load_bars,
    parse_symbol,
)
from lib.registry import CATEGORIES, DEFINITIONS, available_keys, compute_all, spec_title

st.set_page_config(page_title="Technical Analysis", page_icon="📈", layout="wide")

store.init_session()
ss = st.session_state


# --------------------------------------------------------------------------
# sidebar: what to chart
# --------------------------------------------------------------------------

def _pick_from_watchlist() -> None:
    chosen = ss.get("watchlist_pick")
    if chosen:
        ss["symbol_input"] = chosen


with st.sidebar:
    # The nav above labels this page from its filename ("app"); the title makes
    # the sidebar self-describing without renaming the documented entry point.
    st.markdown("## 📈 Technical Analysis")
    st.markdown("### Chart")
    st.text_input(
        "Ticker or ratio", key="symbol_input",
        help="A single ticker (`SPY`) or a ratio of two (`VUG/VTV`).",
    )

    if ss["watchlist"]:
        st.selectbox(
            "Watchlist", options=ss["watchlist"], index=None,
            placeholder="Jump to…", key="watchlist_pick",
            on_change=_pick_from_watchlist, label_visibility="collapsed",
        )

    star, unstar = st.columns(2)
    current_symbol = ss["symbol_input"].strip().upper()
    if star.button("☆ Save", key="wl_add", width="stretch", disabled=not current_symbol,
                   help="Add this symbol to the watchlist"):
        ss["watchlist"] = sorted(set(ss["watchlist"]) | {current_symbol})
        store.save_watchlist(ss["watchlist"])
        st.rerun()
    if unstar.button("✕ Remove", key="wl_remove", width="stretch",
                     disabled=current_symbol not in ss["watchlist"]):
        ss["watchlist"] = [w for w in ss["watchlist"] if w != current_symbol]
        store.save_watchlist(ss["watchlist"])
        st.rerun()

    st.radio("Timeframe", TIMEFRAMES, key="timeframe", horizontal=True)
    st.select_slider("Lookback", options=list(LOOKBACKS), key="lookback")


# --------------------------------------------------------------------------
# load the data
# --------------------------------------------------------------------------

if demo_mode():
    st.error(
        "**SYNTHETIC DEMO DATA — these are not real market prices.** "
        "`TA_DEMO_DATA` is set, so every series is randomly generated. "
        "Unset it to chart live data from Yahoo Finance.",
        icon="🧪",
    )

try:
    symbol = parse_symbol(ss["symbol_input"])
    with st.spinner(f"Loading {symbol.label}…"):
        bars = load_bars(symbol, ss["timeframe"], ss["lookback"])
except DataError as exc:
    st.error(str(exc), icon="⚠️")
    st.stop()

for message in bars.warnings:
    st.info(message, icon="ℹ️")


# --------------------------------------------------------------------------
# sidebar: indicators
# --------------------------------------------------------------------------

allowed = available_keys(bars)
blocked = [k for k in DEFINITIONS if k not in allowed]


def _param_widget(spec: dict, param, key: str):
    """Render one parameter widget and write the value straight back to the spec."""
    value = spec["params"].get(param.key, param.default)

    if param.kind == "int":
        return st.number_input(
            param.label, min_value=int(param.minimum), max_value=int(param.maximum),
            value=int(value), step=int(param.step or 1), key=key, help=param.help or None,
        )
    if param.kind == "float":
        return st.number_input(
            param.label, min_value=float(param.minimum), max_value=float(param.maximum),
            value=float(value), step=float(param.step or 0.1), key=key,
            help=param.help or None, format="%.3f",
        )
    if param.kind == "date":
        parsed = pd.Timestamp(value).date() if value else None
        picked = st.date_input(
            param.label, value=parsed, key=key, help=param.help or None,
            min_value=bars.frame.index[0].date(), max_value=bars.frame.index[-1].date(),
        )
        return picked.isoformat() if isinstance(picked, dt.date) else None
    return st.checkbox(param.label, value=bool(value), key=key, help=param.help or None)


with st.sidebar:
    st.markdown("### Indicators")

    labels = {k: DEFINITIONS[k].label for k in allowed}
    grouped = [
        (cat, [k for k in allowed if DEFINITIONS[k].category == cat])
        for cat in CATEGORIES
    ]
    options = [k for _, keys in grouped for k in keys]

    add_col, btn_col = st.columns([3, 1])
    choice = add_col.selectbox(
        "Add indicator", options=options,
        format_func=lambda k: f"{labels[k]}  ·  {DEFINITIONS[k].category}",
        key="add_choice", label_visibility="collapsed",
    )
    if btn_col.button("Add", key="add_indicator", width="stretch"):
        store.add_spec(choice)
        st.rerun()

    if blocked:
        st.caption(
            "Unavailable here (no volume series): "
            + ", ".join(DEFINITIONS[k].label for k in blocked)
        )

    if not ss["specs"]:
        st.caption("No indicators yet — add one above.")

    remove_id = None
    for spec in ss["specs"]:
        definition = DEFINITIONS[spec["key"]]
        supported = spec["key"] in allowed
        title = spec_title(spec) + ("" if supported else "  ⛔")
        with st.expander(title, expanded=False):
            if not supported:
                st.caption("Skipped: this series has no volume.")

            head, tail = st.columns([1, 2])
            spec["color"] = head.color_picker(
                "Colour", value=spec["color"], key=f"c_{spec['id']}",
                label_visibility="collapsed",
            )
            spec["visible"] = tail.toggle(
                "Visible", value=spec.get("visible", True), key=f"v_{spec['id']}"
            )

            for param in definition.params:
                spec["params"][param.key] = _param_widget(
                    spec, param, f"p_{spec['id']}_{param.key}"
                )

            if st.button("Remove", key=f"rm_{spec['id']}", width="stretch"):
                remove_id = spec["id"]

    if remove_id:
        store.remove_spec(remove_id)
        st.rerun()


results = compute_all(bars, ss["specs"])


# --------------------------------------------------------------------------
# sidebar: signals, layouts, appearance
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Signals")
    st.toggle("Mark signals on chart", key="show_signals")

    applicable = sig.available_types(results)
    events = pd.DataFrame(columns=sig.COLUMNS)

    if ss["show_signals"]:
        if not applicable:
            st.caption("Add an indicator that produces signals (MACD, RSI, …).")
        else:
            keys = [t.key for t in applicable]
            if ss["enabled_signals"] is None:
                ss["enabled_signals"] = keys
            picked = st.multiselect(
                "Signal types", options=keys,
                default=[k for k in ss["enabled_signals"] if k in keys],
                format_func=lambda k: sig.SIGNAL_TYPES[k].label,
                key="signal_pick", label_visibility="collapsed",
            )
            ss["enabled_signals"] = picked

            mas = [r for r in results if r.key in ("sma", "ema")]
            if len(mas) >= 2 and "ma_cross" in picked:
                ids = [r.spec_id for r in mas]
                names = {r.spec_id: r.label for r in mas}
                fast_default = ids.index(ss["ma_fast_id"]) if ss["ma_fast_id"] in ids else 0
                slow_default = ids.index(ss["ma_slow_id"]) if ss["ma_slow_id"] in ids else len(ids) - 1
                fcol, scol = st.columns(2)
                ss["ma_fast_id"] = fcol.selectbox(
                    "Fast MA", ids, index=fast_default, format_func=names.get)
                ss["ma_slow_id"] = scol.selectbox(
                    "Slow MA", ids, index=slow_default, format_func=names.get)

            events = sig.place_markers(
                sig.detect(
                    bars, results,
                    {"ma_fast_id": ss["ma_fast_id"], "ma_slow_id": ss["ma_slow_id"]},
                    enabled=set(picked),
                ),
                bars,
            )

    st.markdown("### Layouts")
    layouts = store.load_layouts()
    name_col, save_col = st.columns([3, 1])
    layout_name = name_col.text_input(
        "Layout name", key="layout_name", placeholder="e.g. Swing setup",
        label_visibility="collapsed",
    )
    if save_col.button("Save", key="save_layout", width="stretch", disabled=not layout_name.strip()):
        store.save_layout(layout_name, store.current_layout())
        st.success(f"Saved “{layout_name.strip()}”.")

    if layouts:
        pick_col, load_col, del_col = st.columns([3, 1, 1])
        chosen_layout = pick_col.selectbox(
            "Saved layouts", options=sorted(layouts), key="layout_pick",
            label_visibility="collapsed",
        )
        if load_col.button("Load", key="load_layout", width="stretch"):
            # Queued rather than applied here: these keys already have widgets.
            store.queue_layout(layouts[chosen_layout])
            st.rerun()
        if del_col.button("Del", key="delete_layout", width="stretch"):
            store.delete_layout(chosen_layout)
            st.rerun()

    st.markdown("### Appearance")
    st.radio("Theme", list(("Dark", "Light")), key="theme", horizontal=True)
    st.radio("Price style", ("Candles", "Line"), key="price_style", horizontal=True)
    st.toggle("Unified hover", key="unified_hover",
              help="Show every pane's value for the hovered date in one tooltip.")


# --------------------------------------------------------------------------
# main area
# --------------------------------------------------------------------------

view = bars.view
last = view["close"].iloc[-1]
first = view["close"].iloc[0]
change = (last / first - 1.0) * 100.0 if first else float("nan")

header, m1, m2, m3 = st.columns([3, 1, 1, 1])
header.markdown(f"## {bars.symbol.label}")
header.caption(
    f"{bars.timeframe} · {ss['lookback']} · {len(view):,} bars · "
    f"{view.index[0]:%Y-%m-%d} → {view.index[-1]:%Y-%m-%d}"
    + ("  ·  ratio of adjusted closes" if bars.is_ratio else "")
)
m1.metric("Last", f"{last:,.4g}")
m2.metric(f"Change ({ss['lookback']})", f"{change:,.1f}%")
m3.metric("Signals", f"{len(events):,}" if ss["show_signals"] else "off")

if bars.is_ratio and ss["price_style"] == "Candles":
    st.caption(
        "Ratio candles are synthetic (open/open, high/high, …). The close is exact; "
        "the wicks are an approximation — daily bars do not record when each leg "
        "made its own extreme. Switch to *Line* for the exact ratio."
    )

figure = build_figure(
    bars, results, events if ss["show_signals"] else None,
    price_style=ss["price_style"], theme=ss["theme"],
    unified_hover=ss["unified_hover"],
)
st.plotly_chart(figure, width="stretch", config=modebar_config(bars), theme=None)

if ss["show_signals"] and not events.empty:
    with st.expander(f"Signal log — {len(events):,} events", expanded=False):
        table = events[["date", "label", "direction", "detail"]].iloc[::-1]
        st.dataframe(
            table, width="stretch", hide_index=True,
            column_config={
                "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "label": "Signal",
                "direction": "Bias",
                "detail": "Context",
            },
        )

st.caption(
    "Educational / analytical tool. Indicator values are computed over the full "
    "available history and then windowed, so lines are warmed up at the left edge. "
    "Nothing here is investment advice."
)
