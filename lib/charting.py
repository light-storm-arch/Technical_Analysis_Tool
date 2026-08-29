"""Builds the Plotly figure: price pane on top, oscillator panes stacked below.

All panes share one x-axis, so zooming or panning any of them moves the whole
stack together, and a crosshair spike is drawn across every pane at once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib.data import Bars
from lib.registry import DEFINITIONS, DOWN, IndicatorResult, MUTED, UP
from lib.signals import DIRECTION_COLORS, MARKER_SYMBOLS

# Relative vertical weight of each pane. The price pane dominates; volume is
# squatter than the oscillators because its shape reads fine when compressed.
PRICE_WEIGHT = 3.4
PANE_WEIGHTS = {"volume": 0.85}
DEFAULT_PANE_WEIGHT = 1.15

THEMES = {
    "Dark": {
        "template": "plotly_dark",
        "paper": "#0e1117",
        "plot": "#0e1117",
        "grid": "rgba(255,255,255,0.06)",
        "text": "#d6dae3",
    },
    "Light": {
        "template": "plotly_white",
        "paper": "#ffffff",
        "plot": "#ffffff",
        "grid": "rgba(0,0,0,0.07)",
        "text": "#1f2430",
    },
}


def _pane_order(results: list[IndicatorResult]) -> list[str]:
    """Price first, then subplot panes in the order the user added them."""
    order: list[str] = []
    for r in results:
        if r.pane != "price" and r.pane not in order:
            order.append(r.pane)
    return ["price"] + order


def _clip(series: pd.Series, start: pd.Timestamp) -> pd.Series:
    """Restrict a series to the display window, keeping any future rows.

    Ichimoku's projected cloud lives on dates *after* the last bar, so the
    upper bound is deliberately open.
    """
    return series.loc[series.index >= start]


def _add_trace(fig, trace, row, start, show_legend=True):
    y = _clip(trace.y, start)
    if y.dropna().empty:
        return

    if trace.kind == "bar":
        marker = {"color": list(trace.colors.reindex(y.index))} if trace.colors is not None \
            else {"color": trace.color}
        fig.add_trace(
            go.Bar(x=y.index, y=y.to_numpy(), name=trace.name, marker=marker,
                   opacity=trace.opacity, showlegend=show_legend and trace.legend,
                   hovertemplate="%{y:,.4~s}<extra>" + trace.name + "</extra>"),
            row=row, col=1,
        )
        return

    mode = "markers" if trace.kind == "markers" else "lines"
    hover = {"hovertemplate": "%{y:,.4f}<extra>" + trace.name + "</extra>"} \
        if trace.hover else {"hoverinfo": "skip"}
    fig.add_trace(
        go.Scatter(
            x=y.index, y=y.to_numpy(), name=trace.name, mode=mode,
            line=dict(color=trace.color, width=trace.width, dash=trace.dash),
            marker=dict(color=trace.color, size=trace.marker_size, symbol=trace.marker_symbol),
            fill=trace.fill, fillcolor=trace.fillcolor, opacity=trace.opacity,
            showlegend=show_legend and trace.legend,
            connectgaps=False, **hover,
        ),
        row=row, col=1,
    )


def _add_price(fig, bars: Bars, style: str, row: int = 1):
    view = bars.view
    label = bars.symbol.label

    if style == "Line" or view[["open", "high", "low"]].isna().all().all():
        fig.add_trace(
            go.Scatter(
                x=view.index, y=view["close"].to_numpy(), name=label, mode="lines",
                line=dict(color="#4c8dff", width=1.8),
                hovertemplate="%{y:,.4f}<extra>" + label + "</extra>",
            ),
            row=row, col=1,
        )
        return

    fig.add_trace(
        go.Candlestick(
            x=view.index, open=view["open"], high=view["high"],
            low=view["low"], close=view["close"], name=label,
            increasing_line_color=UP, decreasing_line_color=DOWN,
            increasing_fillcolor=UP, decreasing_fillcolor=DOWN,
            line=dict(width=1.0), showlegend=False,
        ),
        row=row, col=1,
    )


def _add_signals(fig, events: pd.DataFrame, row: int = 1):
    """One scatter trace per direction, with a per-point symbol for the type."""
    if events.empty:
        return
    for direction, group in events.groupby("direction", sort=False):
        symbols = [MARKER_SYMBOLS.get(t, "circle") for t in group["type"]]
        text = [
            f"<b>{lab}</b><br>{date:%Y-%m-%d}" + (f"<br>{det}" if det else "")
            for lab, date, det in zip(group["label"], group["date"], group["detail"])
        ]
        fig.add_trace(
            go.Scatter(
                x=group["date"], y=group["y"], mode="markers",
                name={"bull": "Bullish", "bear": "Bearish"}.get(direction, "Context"),
                marker=dict(
                    symbol=symbols, size=10,
                    color=DIRECTION_COLORS.get(direction, MUTED),
                    line=dict(width=1, color="rgba(0,0,0,0.45)"),
                ),
                hoverinfo="text", hovertext=text, legendgroup=f"signal-{direction}",
            ),
            row=row, col=1,
        )


def build_figure(
    bars: Bars,
    results: list[IndicatorResult],
    events: pd.DataFrame | None = None,
    *,
    price_style: str = "Candles",
    theme: str = "Dark",
    unified_hover: bool = True,
) -> go.Figure:
    """Assemble the whole stacked figure."""
    palette = THEMES.get(theme, THEMES["Dark"])
    panes = _pane_order(results)
    weights = [PRICE_WEIGHT] + [PANE_WEIGHTS.get(p, DEFAULT_PANE_WEIGHT) for p in panes[1:]]
    total = sum(weights)

    # One title per pane, taken from the first indicator occupying it -- a
    # comprehension over results would emit a title per *instance* and shift
    # every label down when two RSIs share a pane.
    by_pane = {}
    for r in results:
        by_pane.setdefault(r.pane, DEFINITIONS[r.key].pane_label or r.pane)
    titles = [""] + [by_pane.get(p, p) for p in panes[1:]]

    fig = make_subplots(
        rows=len(panes), cols=1, shared_xaxes=True,
        vertical_spacing=0.022,
        row_heights=[w / total for w in weights],
        subplot_titles=titles if len(panes) > 1 else None,
    )

    start = bars.view_start
    _add_price(fig, bars, price_style)

    for result in results:
        row = panes.index(result.pane) + 1
        for trace in result.traces:
            _add_trace(fig, trace, row, start)
        for hline in result.hlines:
            fig.add_hline(
                y=hline.y, row=row, col=1, line_width=1,
                line_dash=hline.dash, line_color=hline.color, opacity=0.55,
                annotation_text=hline.label, annotation_position="right",
                annotation_font_size=9, annotation_font_color=hline.color,
            )

    if events is not None:
        _add_signals(fig, events)

    # ---- axes -----------------------------------------------------------
    for i, pane in enumerate(panes, start=1):
        yranges = [r.yrange for r in results if r.pane == pane and r.yrange]
        fig.update_yaxes(
            row=i, col=1, gridcolor=palette["grid"], zeroline=False,
            showspikes=True, spikemode="across", spikesnap="cursor",
            spikethickness=1, spikedash="dot", spikecolor=MUTED,
            range=list(yranges[0]) if yranges else None,
            fixedrange=False,
        )
        fig.update_xaxes(
            row=i, col=1, gridcolor=palette["grid"],
            showspikes=True, spikemode="across", spikesnap="cursor",
            spikethickness=1, spikedash="dot", spikecolor=MUTED,
        )

    # Hide non-trading days so daily candles sit shoulder to shoulder.  Only
    # valid on daily bars -- a weekly bar legitimately spans a weekend.
    if bars.timeframe == "Daily":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    fig.update_layout(
        template=palette["template"],
        paper_bgcolor=palette["paper"],
        plot_bgcolor=palette["plot"],
        font=dict(color=palette["text"], size=12),
        height=460 + 150 * (len(panes) - 1),
        margin=dict(l=8, r=56, t=28, b=8),
        hovermode="x unified" if unified_hover else "closest",
        hoverdistance=1 if unified_hover else 20,
        dragmode="pan",
        barmode="overlay",
        bargap=0.12,
        legend=dict(orientation="h", yanchor="bottom", y=1.005, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis_rangeslider_visible=False,
        uirevision=f"{bars.symbol.label}|{bars.timeframe}",
    )
    for annotation in fig.layout.annotations:
        # make_subplots centres pane titles; left-aligned reads better here
        if annotation.text in titles and annotation.text:
            annotation.update(x=0, xanchor="left", font=dict(size=11, color=MUTED))

    return fig


def modebar_config(bars: Bars) -> dict:
    """Plotly config: PNG export names itself after the chart, pan/zoom enabled."""
    stem = bars.symbol.label.replace("/", "-")
    return {
        "scrollZoom": True,
        "displaylogo": False,
        "toImageButtonOptions": {
            "format": "png",
            "filename": f"{stem}_{bars.timeframe.lower()}",
            "scale": 2,
        },
        "modeBarButtonsToRemove": ["select2d", "lasso2d"],
    }
