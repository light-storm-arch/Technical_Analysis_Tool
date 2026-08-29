# Technical Analysis Tool

A single-user Streamlit app for charting equities and ETFs with a configurable
stack of technical indicators, automatic signal marking, and ratio charts of two
tickers (`VUG/VTV`) that indicators run on directly.

- **Charts** — candlestick or line price pane with overlays, plus stacked
  oscillator panes on one shared, synchronised x-axis.
- **Indicator Reference** — what each indicator actually measures, its formula,
  and where it stops being informative.

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

Requires Python 3.11 or newer.

### Offline / demo mode

Market data comes from Yahoo Finance via `yfinance`. If Yahoo is unreachable —
a locked-down network, or a rate limit — you can explore the whole UI against
generated data:

```bash
TA_DEMO_DATA=1 streamlit run app.py
```

This is **opt-in only and never a silent fallback**: fabricated prices in a tool
you might make decisions with would be worse than an error message, so without
the variable an unreachable Yahoo produces an error, not a guess. While demo
mode is on, a red banner sits above every chart saying the prices are synthetic.

---

## How it's structured

```
app.py                          Charts page — sidebar, layout, main chart
pages/1_Indicator_Reference.py  Reference page
lib/
  data.py        yfinance fetch, resampling, ratio construction  (cached)
  indicators.py  the maths — one function per indicator, pure pandas/numpy
  registry.py    the indicator catalogue: params, defaults, panes, dispatch
  signals.py     signal detection over the active indicators' output
  charting.py    Plotly figure assembly
  state.py       session state + JSON-backed layouts and watchlist
  reference.py   the prose for the reference page
tests/           pytest suite
```

Three decisions shape the rest:

**`lib/registry.py` is the single source of truth.** One `IndicatorDef` per
indicator declares its category, its pane, and its editable parameters. The
sidebar widgets, the chart builder, the signal engine and the reference page all
read from it, so adding an indicator means adding a definition here and a
function in `indicators.py` — nothing else changes.

**Indicators are computed over the full history, then windowed.** Each ticker's
entire daily history is fetched once and cached; changing the timeframe or the
lookback re-slices locally and costs no network call. Because indicators run on
the full series and only the *display* range is trimmed, a 200-period moving
average is fully warmed up at the left edge of a 1-year chart rather than
starting blank.

**Weekly and monthly bars are resampled from daily data**, not fetched
separately (`open=first, high=max, low=min, close=last, volume=sum`). That keeps
values consistent across timeframes and puts bucket boundaries under our
control. Weekly bars use `W-FRI` so a weekly candle is never labelled with a
Sunday.

Live chart configuration lives in `st.session_state` as a list of indicator
specs — `{id, key, params, color, visible}` — which is what lets multiple
instances of one indicator coexist (the 5 / 50 / 200 SMA case).

---

## Indicators

**Overlays** (price pane) — SMA · EMA · Bollinger Bands · Keltner Channels ·
Ichimoku Cloud · Parabolic SAR · Supertrend · Anchored VWAP

**Subplots** — RSI · MACD · ADX (+DI/−DI) · Stochastic · Williams %R · ATR ·
OBV · Volume

Every parameter is editable in the sidebar, every instance has its own colour, a
visibility toggle and a remove button, and any number of instances of the same
indicator can coexist.

### About the indicator maths

The indicators are implemented from their documented formulas in
`lib/indicators.py` rather than delegating to `pandas-ta`. That library is
published only for Python ≥ 3.12, as a 0.4.x beta, and that beta raises on
Supertrend under pandas 3 — not a dependency worth pinning the app to.

Where TA libraries disagree, this app follows Wilder / TA-Lib / TradingView, and
says so in the code:

| | Convention used here | What `pandas-ta` does |
|---|---|---|
| Wilder smoothing (RMA) | seeded with the SMA of the first *N* values | seeded from bar 0 |
| Bollinger σ | population (`ddof=0`) | `ddof=1`, contradicting its own docstring |
| Parabolic SAR | clamped outside the previous **two** bars | clamps against one bar |
| Ichimoku displacement | `d − 1` positional shift, matching TradingView | same |
| True Range, bar 0 | `high − low` | same |

The seeding difference affects RSI and ADX during warm-up only; the values
converge to machine precision within a few hundred bars.

---

## Signals

Toggle **Mark signals on chart** and the app derives events from whatever
indicators are currently active — nothing fires for an indicator you have not
added, which keeps every marker explainable. Markers are colour-coded by bias
(bullish / bearish / context), shaped by signal family, and hovering one shows
what fired and when. Each type can be switched off individually, and a
collapsible signal log lists every event.

Detected: golden/death cross (fast and slow MA selectable) · MACD signal and
zero-line crosses · RSI overbought/oversold · Stochastic %K/%D crosses *inside*
a zone · Bollinger band breaks and squeezes · ADX rising through its threshold ·
Parabolic SAR flips · Supertrend flips · Williams %R threshold crosses.

---

## Ratio charts

Enter `VUG/VTV` — or any `NUMERATOR/DENOMINATOR` pair. The two series are
inner-joined on their shared trading days, so legs with different histories
start where both exist, and the app tells you how many days overlapped.

Ratio mode defaults to a **line** chart of the ratio of adjusted closes, which
is exact. Synthetic OHLC candles are available too, but note the caveat the app
also shows on screen: `high_a / high_b` is not the true high of the ratio, since
daily bars do not record *when* each leg made its own extreme. The close is
exact; the wicks are an approximation, and each synthetic bar is normalised so
its high and low genuinely bound it.

**Every non-volume indicator runs on the ratio itself** — RSI of `VUG/VTV`, a
50-period SMA of the ratio, ADX of the ratio. Volume-based indicators (Volume,
OBV, Anchored VWAP) are disabled, because a ratio has no volume.

---

## Layouts, watchlist, export

- **Watchlist** — save symbols and ratios from the sidebar; persisted to
  `watchlist.json`.
- **Layouts** — save the whole chart configuration (symbol, timeframe, lookback,
  every indicator spec, signal settings, theme) under a name; persisted to
  `layouts.json` and reloadable across sessions.
- **PNG export** — the camera icon in the Plotly modebar, client-side at 2×.
- **Theme** — dark by default (`.streamlit/config.toml`); the sidebar switches
  the chart between dark and light independently.

Both JSON files live next to `app.py` and are hand-editable. Set `TA_DATA_DIR`
to put them elsewhere.

---

## Tests

```bash
pytest -q
```

107 tests covering the tricky indicators — Ichimoku's forward/back shifts and
future projection, Parabolic SAR's recursion and two-bar clamp, Supertrend's
ratchet, ADX against Wilder's original running-sum smoother, anchored VWAP —
plus resampling rules, ratio construction, signal detection and marker
placement.

Checks come in three kinds: hand-computed values written into the test as
literals, independent re-implementations from the published formula (deliberately
written a different way from the shipped code), and invariants that must hold for
any input.

`pandas-ta` is used as an extra oracle where the conventions agree. Those tests
skip automatically when it is not installed; to run them you need Python ≥ 3.12
and `pip install pandas-ta`.

---

## Data caveats

Prices are split- and dividend-adjusted (`auto_adjust=True`). Yahoo Finance is
an unofficial, occasionally rate-limited source that has changed its column
schema more than once — the loader flattens whatever it gets and caches for ten
minutes to stay under the limits. Adjusted prices with unadjusted volume
introduce a small distortion in volume-weighted indicators across old splits.

This is an analytical and educational tool. Indicators summarise past prices;
they do not predict future ones. Nothing here is investment advice.
