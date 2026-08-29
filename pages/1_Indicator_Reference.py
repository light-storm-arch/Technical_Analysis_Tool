"""Indicator Reference — what each indicator measures, and where it stops working.

Categories, panes and default parameters are read straight from
``lib.registry`` so this page cannot drift out of sync with the chart; only the
prose comes from ``lib.reference``.
"""

from __future__ import annotations

import streamlit as st

from lib.reference import ENTRIES, PREAMBLE
from lib.registry import CATEGORIES, DEFINITIONS

st.set_page_config(page_title="Indicator Reference", page_icon="📖", layout="wide")

CATEGORY_BLURB = {
    "Trend": "Direction and persistence: is there a prevailing move, and is it intact?",
    "Momentum": "Speed and one-sidedness of recent movement, usually bounded and oscillating.",
    "Volatility": "How much price is moving, independent of which way.",
    "Volume": "Participation — the only inputs here not derived from price alone.",
}


def _format_default(param) -> str:
    if param.default is None:
        return "start of visible range"
    if isinstance(param.default, float):
        return f"{param.default:g}"
    return str(param.default)


def render_entry(key: str) -> None:
    definition = DEFINITIONS[key]
    entry = ENTRIES.get(key)

    st.markdown(f"### {definition.label}")
    pane = "Overlay — drawn on the price pane" if definition.is_overlay \
        else "Subplot — drawn in its own pane below price"
    st.caption(f"**{definition.category}** · {pane}")

    if entry is None:
        st.info("Explanation pending for this indicator.")
        return

    st.markdown(f"*{entry.headline}*")

    st.markdown("**What it is really measuring**")
    st.markdown(entry.intuition)

    st.markdown("**The maths**")
    for latex, caption in entry.formulas:
        st.latex(latex)
        if caption:
            st.caption(caption)

    st.markdown("**Parameters**")
    st.table(
        {
            "Parameter": [p.label for p in definition.params],
            "Default": [_format_default(p) for p in definition.params],
            "What changing it does": [p.help or "—" for p in definition.params],
        }
    )

    st.markdown("**How to use it**")
    st.markdown(entry.usage)

    st.markdown("**Where it misleads you**")
    st.markdown(entry.pitfalls)


st.title("Indicator Reference")
st.markdown(PREAMBLE)
st.divider()

tabs = st.tabs(list(CATEGORIES))
for tab, category in zip(tabs, CATEGORIES):
    with tab:
        st.caption(CATEGORY_BLURB.get(category, ""))
        keys = [k for k, d in DEFINITIONS.items() if d.category == category]
        for i, key in enumerate(keys):
            if i:
                st.divider()
            render_entry(key)

st.divider()
st.caption(
    "Nothing on this page is investment advice. Indicators summarise past prices; "
    "they do not predict future ones."
)
