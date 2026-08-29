r"""Explanatory content for the Indicator Reference page.

Kept as data rather than page markup so it sits next to :mod:`lib.registry`:
the page renders categories, panes and default parameters straight from the
registry, and only the prose lives here.  Add an indicator to the registry and
the reference page will list it -- with an "explanation pending" note if you
forget to write an entry, which is a louder reminder than silence.

The tone is deliberately conceptual.  Rules like "buy when RSI crosses 30" are
easy to write down and nearly useless without the reasoning that says when the
rule applies, so each entry tries to explain what the arithmetic is actually
measuring and where that measurement stops being informative.
"""

from __future__ import annotations

from dataclasses import dataclass

PREAMBLE = """
Every indicator here is a **summary statistic of past prices**.  None of them
contains information the price series does not already have; what they buy you
is a specific, repeatable way of looking at it.  So the useful question about
any of them is never "what is it saying?" but *"what does this arithmetic
actually measure, and is that the thing I care about right now?"*

Three ideas make the rest of this page easier to read:

**Lag is not a defect, it is the price of smoothing.**  Any average of the last
N bars must be roughly N/2 bars behind the data.  You can buy responsiveness by
shortening the window, and you pay for it in false starts.  There is no setting
that gives you both, and searching for one is how people end up over-fitting.

**Most indicators fall into two camps, and they disagree by design.**
Trend-following tools (moving averages, Supertrend, SAR, ADX) assume moves
persist.  Mean-reversion tools (RSI, Stochastic, %R, Bollinger touches) assume
moves exhaust.  Both are right sometimes.  Knowing *which regime you are in* is
usually worth more than any single signal, which is why a trend-strength filter
such as ADX belongs next to your oscillators.

**Confluence only counts when the inputs are independent.**  RSI, Stochastic and
Williams %R agreeing is close to no confirmation at all -- %R and raw %K are the
same number on different scales, and all three are functions of recent closes.
Price agreeing with *volume*, or a daily signal agreeing with a weekly one, is
real corroboration.  Stacking three momentum oscillators is double-counting
dressed up as evidence.
"""


@dataclass(frozen=True)
class Entry:
    key: str
    headline: str
    intuition: str
    formulas: tuple[tuple[str, str], ...]
    usage: str
    pitfalls: str


ENTRIES: dict[str, Entry] = {e.key: e for e in [

    Entry(
        key="sma",
        headline="The market's centre of gravity over a fixed window.",
        intuition="""
Every close in the window gets an equal vote, and votes are only counted while
they are inside it.  That second half matters more than people expect: an SMA
can turn *because of the bar that just fell out the back*, with nothing new
having happened.  If a 20-day SMA rolls over the day a huge down-bar from three
weeks ago drops out, the "signal" is an artefact of bookkeeping.

The **slope** is the honest part — it is the average direction of the last N
bars.  The **level** is a memory: it says where consensus price has been, which
is why it so often acts as support or resistance without any mechanism forcing
it to.
""",
        formulas=((r"\mathrm{SMA}_t(N) = \frac{1}{N}\sum_{i=0}^{N-1} P_{t-i}",
                   "An unweighted mean of the last N closes."),),
        usage="""
Read it three ways, in increasing order of reliability: the **slope** for trend
direction, **price relative to the line** for regime, and **one MA against
another** for a change of regime.  The 50/200 pair is watched mainly because so
many people watch it — the reference point is partly self-fulfilling, which is
a real effect, not a reason to be smug about it.

Multiple lengths on one chart (5 / 50 / 200) are worth more than any single
one: their *spacing* tells you whether short-term and long-term participants
currently agree.
""",
        pitfalls="""
Roughly N/2 bars of lag.  Equal weighting keeps a single outlier at full
influence until it exits the window, then removes it abruptly.  In a range,
price crosses the line continually and every cross is a whipsaw — an SMA cross
system has no way to know it is in a range, which is why it must be paired with
something that does.
""",
    ),

    Entry(
        key="ema",
        headline="A moving average with a fading memory instead of a hard cutoff.",
        intuition="""
The newest close gets weight α = 2/(N+1); everything older is discounted
geometrically and never entirely leaves.  That removes the SMA's drop-off
artefact — nothing ever falls out of the window — at the cost of the recent
bars dominating, so the line turns sooner and moves more.

An EMA and an SMA of the same N are not the same amount of smoothing.  The
EMA's centre of mass is about (N−1)/2 bars back, similar in lag but with a
different response: it reacts to a shock immediately and then decays, where an
SMA absorbs it flat and spits it out N bars later.
""",
        formulas=(
            (r"\mathrm{EMA}_t = \alpha P_t + (1-\alpha)\,\mathrm{EMA}_{t-1},"
             r"\qquad \alpha = \frac{2}{N+1}",
             "Recursive form. This app seeds it with the SMA of the first N bars "
             "(TradingView's convention), so values are reproducible bar-for-bar."),
        ),
        usage="""
Use it where responsiveness matters more than stability — shorter horizons,
trailing stops, the inputs to MACD.  If you are trying to define a *regime*
rather than trade a turn, the SMA's stubbornness is usually the better property.
""",
        pitfalls="""
Faster means earlier *and* wronger more often; there is no free lunch in the
choice of α.  Because the tail never fully decays, an EMA carries a trace of
very old data forever — usually irrelevant, occasionally surprising after a
structural break such as a merger or a redenomination.
""",
    ),

    Entry(
        key="bbands",
        headline="A moving average wearing a volatility-scaled envelope.",
        intuition="""
The bands ask a normalised question: *how unusual is this price relative to how
much this instrument has been moving lately?*  Because the width is computed
from the same window as the mean, the envelope breathes — quiet periods pull it
in, violent periods push it out.  So "touching the upper band" is not one event
with one meaning; in a calm market it is a small move, in a wild one it is a
large one, and the indicator has already adjusted for that.

Two derived numbers do most of the real work.  **%b** says where price sits
inside the channel on a 0–1 scale, which makes different instruments
comparable.  **Bandwidth** ignores price entirely and tracks only how wide the
channel is — a pure volatility series.
""",
        formulas=(
            (r"\text{mid} = \mathrm{SMA}_N(P) \qquad "
             r"\text{upper/lower} = \text{mid} \pm k\,\sigma_N(P)",
             "σ is the population standard deviation over the same N bars."),
            (r"\%b = \frac{P - \text{lower}}{\text{upper} - \text{lower}} \qquad "
             r"\text{bandwidth} = \frac{\text{upper} - \text{lower}}{\text{mid}}",
             "Location inside the channel, and the channel's own width."),
        ),
        usage="""
Bandwidth reaching a multi-month low is the **squeeze**: volatility has
compressed, and compressed volatility tends to expand.  Note what that does
*not* tell you — a squeeze has no direction.  It says a move is likelier; it
says nothing about which way, so it belongs with a directional input rather
than alone.

%b is the better way to use the bands for comparison, because "price at 1.02"
means the same thing on a quiet bond ETF as on a volatile small cap.
""",
        pitfalls="""
The "95% of prices fall within 2σ" intuition assumes normally distributed,
independent returns.  Real returns are fat-tailed and autocorrelated, so band
touches happen far more often than the Gaussian implies — containment is
typically nearer 85–90% than 95%.  Do not treat a touch as a rare event.

The bigger trap: in a strong trend price **walks the band**, closing outside it
day after day.  That is the signature of strength, not exhaustion.  Selling
every upper-band tag is the classic way to lose money with this indicator, and
it is exactly when a trend filter would have told you to stand down.
""",
    ),

    Entry(
        key="keltner",
        headline="The same idea as Bollinger, measured with a different ruler.",
        intuition="""
Bollinger measures the dispersion of **closes**; Keltner measures the average
size of a **bar**, gaps included, through ATR.  That single substitution
changes the character of the channel.  Keltner does not widen when closes get
jumpy but ranges stay small, and it *does* widen on overnight gaps that
close-to-close deviation never sees.  The result is a smoother, steadier
envelope that describes the terrain rather than reacting to it.
""",
        formulas=(
            (r"\text{mid} = \mathrm{EMA}_n(P) \qquad "
             r"\text{upper/lower} = \text{mid} \pm m \cdot \mathrm{ATR}_a",
             "An EMA centreline offset by a multiple of Average True Range."),
        ),
        usage="""
Two jobs it does better than Bollinger.  First, riding a trend: because the
channel is calmer, price holding the upper half is a cleaner statement.
Second, the classic squeeze test — Bollinger Bands contracting *inside* the
Keltner channel means close-to-close dispersion has fallen below typical bar
range, an unusually specific kind of quiet.  (This app's own squeeze flag uses
the simpler bandwidth-at-a-low definition so it needs only one indicator, but
running both and comparing them by eye gives you the original test.)
""",
        pitfalls="""
ATR is an absolute price amount, not a percentage, so the same multiplier
behaves very differently at 10 and at 400 — be careful reading long histories.
And because ATR includes gaps, an earnings gap inflates the channel for the
whole ATR window afterwards.
""",
    ),

    Entry(
        key="ichimoku",
        headline="A whole analytical frame — trend, support, and confirmation — in one picture.",
        intuition="""
The thing to notice first is that Ichimoku's lines are **midpoints of ranges**,
not averages of closes: (highest high + lowest low) / 2.  That makes each line a
statement about the equilibrium of the *range* — the midpoint between the most
optimistic and most pessimistic prices of the period — and it is completely
insensitive to how price wandered in between.  Where a moving average is pulled
around by the path, these lines only move when a new extreme is set or an old
one rolls out.

The cloud is that equilibrium **projected forward**, so support and resistance
are drawn on the chart before price arrives.  Its thickness is the disagreement
between a fast and a slow equilibrium: thick cloud, prices far apart, a barrier
that took a wide range to build.  Chikou is the simplest possible memory check —
today's close drawn back against where price was N bars ago.
""",
        formulas=(
            (r"\text{Tenkan} = \frac{\max(H_{9}) + \min(L_{9})}{2} \qquad "
             r"\text{Kijun} = \frac{\max(H_{26}) + \min(L_{26})}{2}",
             "Conversion and base lines: fast and slow range midpoints."),
            (r"\text{Senkou A} = \frac{\text{Tenkan} + \text{Kijun}}{2}\ \ \text{shifted } +d "
             r"\qquad \text{Senkou B} = \frac{\max(H_{52}) + \min(L_{52})}{2}\ \ \text{shifted } +d",
             "The two cloud boundaries, drawn d periods into the future."),
            (r"\text{Chikou} = P_t\ \ \text{shifted } -d",
             "Today's close plotted d periods back."),
        ),
        usage="""
Use it as a **filter first and a trigger second**.  Price above the cloud, above
a rising Kijun, with the cloud ahead also rising, is a coherent uptrend and the
Tenkan/Kijun cross becomes a reasonable entry within it.  The same cross against
the cloud is noise.

The parts answer different questions, and reading them as a set is the point:
the cloud gives regime, Kijun gives the level that matters, Tenkan gives timing,
and chikou asks whether today's price is genuinely better than it was — if
chikou is buried inside old candles, price has gone nowhere.
""",
        pitfalls="""
**The cloud is not a forecast.**  It is old data drawn to the right of the last
bar.  It tells you where equilibrium *was* 26 periods ago, not where price is
going, and it will change as new bars arrive.

**Chikou is a lookahead trap.**  Confirmation from it necessarily arrives d bars
late; a backtest that reads chikou at its plotted position is reading the
future.  This is one of the most common ways Ichimoku strategies show fake
results.

The 9/26/52 defaults come from the six-day Japanese trading week they were
designed for.  They have no special significance on a five-day week — they
survive because everyone uses them, not because they are optimal.

Finally, a counting subtlety: `displacement = 26` here means "plotted 26 periods
ahead, counting the current bar as the first", i.e. a shift of 25 bars.  That
matches TradingView's built-in Ichimoku, so charts line up.
""",
    ),

    Entry(
        key="psar",
        headline="A trailing stop that gets greedier the better the trade goes.",
        intuition="""
This is trade *management* wearing an indicator's clothes.  The stop starts at
the previous extreme and creeps toward price by a fraction of the remaining
distance each bar; every time the trade makes a new extreme in your favour, that
fraction is bumped up.  So a trend that keeps working has its stop closing in
faster and faster — the parabola in the name.

The consequence people underrate: it is **always in the market**.  There is no
flat state.  When it stops out, it does not go to cash, it reverses.  Every
reading is either long or short, so half of what it produces in a directionless
market is guaranteed to be wrong.
""",
        formulas=(
            (r"\mathrm{SAR}_{t+1} = \mathrm{SAR}_t + \mathrm{AF}\,(\mathrm{EP} - \mathrm{SAR}_t)",
             "EP is the extreme price of the current trend; AF rises by `step` at each "
             "new extreme, capped at `max AF`, and resets on a flip."),
            (r"\mathrm{SAR}_{t+1} \notin [\,\min(L_{t},L_{t-1}),\ \max(H_{t},H_{t-1})\,]",
             "Wilder's clamp: the stop may not sit inside the last two bars' range. "
             "(TA-Lib and this app use two bars; some libraries use only one, which "
             "is why SAR values differ slightly between packages.)"),
        ),
        usage="""
Best used for what it is: an **exit and trailing-stop rule**, applied only in
the direction a separate trend filter already sanctions.  Take the long flips
when ADX says a trend exists and Supertrend or the cloud agrees; ignore the
short flips entirely if you are only trading long.  Used that way its greediness
is a feature — it protects profit exactly when a move is accelerating.
""",
        pitfalls="""
In a range it flips relentlessly, and the acceleration guarantees it: as soon as
the stop tightens, ordinary noise reaches it.  Raising `max AF` makes this worse,
not better.

Because AF resets on every flip, a series of whipsaws leaves the stop far from
price at exactly the moment the real move begins — the indicator is slowest
right after it has been wrong most often.
""",
    ),

    Entry(
        key="supertrend",
        headline="An ATR band that is only ever allowed to tighten.",
        intuition="""
Start with a band a few ATRs either side of the bar's midpoint.  On its own that
band is noisy — it would jump around with every change in volatility.  The trick
is the **ratchet**: while the trend is unchanged, the band may move toward price
but never away from it.  A single quiet bar cannot loosen your stop, and a
single wide bar cannot push it out.

That is what turns a volatility envelope into a clean two-state machine.  The
line you see is whichever side of the ratchet is currently active, and it flips
only when the close breaks the *opposite* band — a threshold that has been
tightening the whole time.
""",
        formulas=(
            (r"\text{basic}_{\pm} = \frac{H+L}{2} \pm m \cdot \mathrm{ATR}_n",
             "The raw bands before ratcheting."),
            (r"\text{lower}_t = \max(\text{basic}_-, \text{lower}_{t-1})\ \text{while up-trend}"
             r"\qquad \text{upper}_t = \min(\text{basic}_+, \text{upper}_{t-1})\ \text{while down-trend}",
             "The ratchet. Direction flips when the close crosses the opposite band."),
        ),
        usage="""
Excellent as a **regime label**: green or red, no interpretation required, which
makes it a good gate on other signals ("only take RSI oversold bounces while
Supertrend is up").  Also a serviceable trailing stop, gentler than SAR because
the band is anchored to volatility rather than to an accelerating fraction.
""",
        pitfalls="""
It is a lagging state machine.  By the time it flips, the move that caused the
flip has already happened — that is inherent, not a tuning problem.

The multiplier is the whole trade-off: small values flip early and often, large
values flip late but survive pullbacks.  Optimising it on past
data is the single easiest way to over-fit this indicator, because the
best-in-hindsight multiplier is extremely sensitive to the sample.
""",
    ),

    Entry(
        key="avwap",
        headline="The average price actually paid since a date you choose.",
        intuition="""
Most indicators describe the *shape* of price.  VWAP describes **positioning**:
weighted by size, this is what everyone who traded since the anchor paid.  If
price is above it, the average participant since your anchor is in profit; below
it, they are not.  That reframes support and resistance in terms of who is
holding what, rather than in terms of geometry.

The anchor is the entire indicator.  Anchoring to an earnings gap answers "are
the people who bought the news winning?"; to a major low, "is the recovery real
for the people who caught it?"; to a policy date, "has the market repriced?"
Pick the anchor where the story you care about starts.
""",
        formulas=(
            (r"\mathrm{AVWAP}_t = \frac{\sum_{i=a}^{t} \mathrm{TP}_i \cdot V_i}"
             r"{\sum_{i=a}^{t} V_i}, \qquad \mathrm{TP} = \frac{H+L+C}{3}",
             "Cumulative from the anchor bar a. Typical price stands in for the "
             "bar's average traded price."),
        ),
        usage="""
Read it as a level, not a signal generator.  Reclaiming an anchored VWAP after
weeks below it says something specific — the average buyer since that event is
whole again — and that tends to change behaviour.  Two anchors at once
(a high and a low) bracket a range in a way that is often more informative than
either alone.
""",
        pitfalls="""
**This is not intraday VWAP.**  True VWAP weights every individual *trade*.  On
daily-or-slower bars each bar contributes a single price and a single volume, so
what you are seeing is an approximation — sound for slow questions about
positioning, wrong for anything resembling execution benchmarking.

The line grows more inert the longer it runs: after a year of accumulated
volume, a single day barely moves it.  That is correct behaviour, but it means
an old anchor stops responding to anything.  And with `auto_adjust` prices,
history is split- and dividend-adjusted while volume is not adjusted the same
way, which introduces a small distortion across very old splits.

Undefined for ratio charts, and disabled there — a ratio has no volume.
""",
    ),

    Entry(
        key="rsi",
        headline="Not how far price moved, but how one-sided the moving was.",
        intuition="""
This is the most misread indicator on the list, and the misreading comes from
skipping what the arithmetic does.  RSI compares the *average size of up-closes*
to the *average size of down-closes*.  It is a measure of **consistency**, not
magnitude.

A stock can rise 20% over a month and print RSI 55 if the path was choppy.  It
can rise 3% and print RSI 80 if it rose every single day.  So "RSI is high"
means "recent movement has been remarkably one-directional" — which is a
statement about *trend quality*, and only sometimes about being stretched.
""",
        formulas=(
            (r"\mathrm{RS} = \frac{\text{Wilder avg gain}_N}{\text{Wilder avg loss}_N}"
             r"\qquad \mathrm{RSI} = 100 - \frac{100}{1 + \mathrm{RS}}",
             "Gains and losses are smoothed with Wilder's average (α = 1/N), which "
             "is why RSI reacts more slowly than its period suggests."),
        ),
        usage="""
The regime decides which reading applies.  **In a range**, the thresholds work
roughly as advertised: one-sidedness exhausts and price mean-reverts.  **In a
trend**, the informative reading is where RSI *fails to go* — in a healthy
uptrend RSI tends to bottom near 40–50 instead of 30, and that floor holding is
itself the bullish evidence.  A trend that suddenly lets RSI reach 30 has
changed character.

Divergence (price makes a new high, RSI does not) is a statement that the new
high was achieved with less consistency than the last one.  That is a genuine
warning, and a terrible trigger — divergences can persist for a very long time
in a strong trend.
""",
        pitfalls="""
**"Overbought" does not mean "about to fall."**  Strong trends hold RSI above 70
for weeks; the indicator is telling you the trend is orderly.  Selling on the
first 70 print in a real trend is the single most common way this indicator
loses people money.

Because the meaning of a threshold depends entirely on the regime, RSI is
half an indicator on its own.  Pair it with something that measures trend
strength (ADX) or trend state (Supertrend, the cloud) so that you know which of
the two readings above you should be using today.
""",
    ),

    Entry(
        key="macd",
        headline="The rate of change of the trend, not the trend.",
        intuition="""
MACD is the gap between a fast and a slow EMA.  That gap is only large when the
fast average is pulling away from the slow one — that is, when the trend is
*accelerating*.  It shrinks when a trend continues at a steady pace, which is
why MACD can fall while price keeps rising.  Understanding that one fact
resolves most confusion about it.

The three components answer three different questions.  The **zero line** is the
two EMAs swapping order: a change of trend.  The **signal cross** is a change in
how fast the gap is opening: a change of acceleration.  The **histogram** is the
distance between those two, and it peaks and turns *before* the MACD line does —
it is the earliest and least reliable of the three, in that order for a reason.
""",
        formulas=(
            (r"\mathrm{MACD} = \mathrm{EMA}_{f}(P) - \mathrm{EMA}_{s}(P)",
             "The gap between a fast and a slow EMA (defaults 12 and 26)."),
            (r"\text{signal} = \mathrm{EMA}_{g}(\mathrm{MACD}) \qquad "
             r"\text{histogram} = \mathrm{MACD} - \text{signal}",
             "The signal line smooths MACD; the histogram is their difference."),
        ),
        usage="""
Choose the component that matches your horizon.  If you are positioning for a
change of trend, the zero-line cross is the relevant event and the signal
crosses are noise.  If you are timing an entry inside a trend you have already
decided on, the signal cross is the trigger and the zero line is old news.

The most useful thing to watch is the histogram *near zero in a flat market*:
that is the indicator telling you it has nothing to say.
""",
        pitfalls="""
**MACD is unnormalised.**  Its units are price units, so its values are not
comparable between instruments, and not even comparable across a long history of
the same instrument — a "big" MACD reading at a price of 20 is a rounding error
at a price of 400.  Never apply a fixed numeric threshold to it.

In a sideways market the signal line crosses constantly and every crossing is
a coin flip.  And because both inputs are EMAs, MACD inherits their lag twice
over: the zero cross in particular confirms a trend change well after it began.
""",
    ),

    Entry(
        key="adx",
        headline="How committed the market is — deliberately blind to direction.",
        intuition="""
+DI and −DI measure how much of the recent movement was upward versus downward,
each normalised by ATR so they are comparable across instruments.  ADX then
measures how far *apart* those two are, smoothed again.

The crucial property is what it discards.  ADX has no opinion about direction; a
strong downtrend and a strong uptrend both produce a high ADX.  What it tells
you is whether the market is *committed* or *arguing with itself*.  That makes
it the natural companion to every oscillator on this page, because it answers
the prior question they all depend on: should I be trading continuation or
exhaustion today?
""",
        formulas=(
            (r"+\mathrm{DI} = 100\,\frac{\mathrm{RMA}_N(+\mathrm{DM})}{\mathrm{ATR}_N}"
             r"\qquad -\mathrm{DI} = 100\,\frac{\mathrm{RMA}_N(-\mathrm{DM})}{\mathrm{ATR}_N}",
             "Directional movement, normalised by ATR. +DM is today's excess high "
             "when it exceeds the excess low, and vice versa."),
            (r"\mathrm{DX} = 100\,\frac{|+\mathrm{DI} - (-\mathrm{DI})|}{+\mathrm{DI} + (-\mathrm{DI})}"
             r"\qquad \mathrm{ADX} = \mathrm{RMA}_N(\mathrm{DX})",
             "DX is the disagreement between the two; ADX smooths it — note this is "
             "the *second* round of smoothing, which is why ADX is so slow."),
        ),
        usage="""
Use it as a switch rather than a signal.  Below roughly 20, the market is
directionless and mean-reversion tools are the appropriate ones.  Above roughly
25 **and rising**, trend-following tools are.  The "and rising" matters: a high
but falling ADX describes a trend that is losing its one-sidedness, which is a
different situation from one that is gaining it.

+DI and −DI crossing tells you direction, but they are far noisier than ADX
itself; the standard use is ADX for permission, the DI pair for sign.
""",
        pitfalls="""
**A falling ADX is not a reversal signal.**  It means the trend is less
one-sided than it was — which happens during perfectly healthy consolidations
inside an ongoing trend, and also at tops.  ADX cannot distinguish those.

Double smoothing makes ADX genuinely slow: by the time it clears 25 a good part
of the move is usually behind you.  Treating a high ADX as a reason to *enter*
late in an extended trend is a well-worn way to buy the top.  It is a filter,
not a trigger.
""",
    ),

    Entry(
        key="stoch",
        headline="Where the close sits inside its recent high-low range.",
        intuition="""
Purely a **position** measure: 100 means the close finished at the top of the
period's range, 0 at the bottom.  Note what it ignores — the path.  It does not
care whether price got there in one jump or twenty small steps, which is exactly
the information RSI is built from.  That is why the two look similar and are not
redundant: RSI measures consistency, Stochastic measures location.

The smoothing chain matters.  Raw %K is jumpy enough to be near-useless, so it
is averaged into %K, which is averaged again into %D.  What you trade is the
relationship between two smoothings of the same number.
""",
        formulas=(
            (r"\%K_{\text{raw}} = 100\,\frac{C - \min(L_n)}{\max(H_n) - \min(L_n)}",
             "Position of the close within the n-period range."),
            (r"\%K = \mathrm{SMA}_{s}(\%K_{\text{raw}}) \qquad \%D = \mathrm{SMA}_{d}(\%K)",
             "The plotted %K is already smoothed; %D smooths it once more."),
        ),
        usage="""
The convention worth keeping is that **crosses only count inside a zone** — a
%K/%D cross in mid-range fires constantly and carries almost no information,
which is why this app only marks crosses that occur in overbought or oversold
territory.

In a trend, the informative reading is again the zone it *refuses* to reach: an
uptrend in which Stochastic never gets below 40 is telling you pullbacks are
being bought before they become pullbacks.
""",
        pitfalls="""
It pins at the extremes during trends and stays there — "embedded" readings —
so it is at its least useful exactly when the market is moving most.

Watch the denominator.  In a very narrow range, (max H − min L) is tiny, so %K
swings the full 0–100 on almost no price movement at all.  The indicator looks
dramatic precisely when nothing is happening.
""",
    ),

    Entry(
        key="willr",
        headline="Raw stochastic %K on a different scale — literally.",
        intuition="""
Williams %R measures the distance of the close *below* the period high, as a
fraction of the period range, on a −100 to 0 scale.  Do the algebra and it is
the same quantity as raw %K:

That is the single most useful thing to know about it.  It is not independent
confirmation of a Stochastic reading; it is the same reading with 100
subtracted and no smoothing applied.
""",
        formulas=(
            (r"\%R = -100\,\frac{\max(H_n) - C}{\max(H_n) - \min(L_n)}",
             "Distance below the period high, as a share of the period range."),
            (r"\%R = \%K_{\text{raw}} - 100",
             "The identity: same measurement, shifted scale."),
        ),
        usage="""
Because it is unsmoothed, it is the most responsive of the three momentum
oscillators here — useful if you specifically want the rawest reading of where
the close landed in its range, for instance to see an intraday-style extreme
that %D would have averaged away.
""",
        pitfalls="""
Noisy, by construction.  And the one that catches people: **running %R alongside
Stochastic is not confluence.**  If both agree you have learned nothing you did
not already know from either — see the note on independence at the top of this
page.  Pick one.
""",
    ),

    Entry(
        key="atr",
        headline="The average size of a bar, gaps included. No direction, no opinion.",
        intuition="""
True Range asks how far price *actually travelled* between one close and the
next, which is why it takes the largest of three candidates rather than just
high minus low: a bar that gaps up and then trades quietly has a small range but
a large true move, and only the gap-aware version notices.

ATR is then the smoothed average of that.  It is not a signal and cannot be one
— it has no sign.  Its job is to be the **denominator** for other decisions: how
far away a stop must sit to survive normal noise, how large a position can be
for a fixed risk, whether today's 2-point move is remarkable or routine.
""",
        formulas=(
            (r"\mathrm{TR}_t = \max\big(H_t - L_t,\ |H_t - C_{t-1}|,\ |L_t - C_{t-1}|\big)",
             "The gap-aware range of a single bar."),
            (r"\mathrm{ATR}_t = \mathrm{RMA}_N(\mathrm{TR})",
             "Wilder-smoothed average of true range."),
        ),
        usage="""
Express things in ATRs and they become comparable across instruments and across
time: a stop 2 ATR away is roughly the same amount of risk on any chart.  Use it
to size, to set stops, and to sanity-check whether a "big move" is actually big.

Rising ATR alongside a trend means real participation and expanding range;
rising ATR in a range often precedes resolution.  Neither tells you the
direction.
""",
        pitfalls="""
It is in price units, so ATR values are meaningless to compare between
instruments — divide by price first.  Wilder smoothing makes it slow to come
back down after a shock, so it can overstate volatility for weeks after a single
violent day.  And it is symmetric: a crash and a melt-up look identical to it.
""",
    ),

    Entry(
        key="obv",
        headline="A running ledger of whether volume arrives on up days or down days.",
        intuition="""
The rule is deliberately crude: if the close was higher, add the *entire* day's
volume; if lower, subtract all of it.  The premise is that volume is the
footprint of conviction, and that whether it accumulates on advances or on
declines says something about who is more motivated.

The important structural point is that **the level is arbitrary** — it depends
entirely on where the series happened to start.  Only the *shape* carries
information.  There is no such thing as a high or low OBV, only a rising or
falling one.
""",
        formulas=(
            (r"\mathrm{OBV}_t = \mathrm{OBV}_{t-1} + \mathrm{sign}(C_t - C_{t-1})\cdot V_t",
             "Volume signed by the direction of the close, accumulated."),
        ),
        usage="""
The one question it answers well: does volume **confirm** the price move?  A
breakout to a new price high while OBV also makes a new high says buying is
arriving with the advance.  A new price high on flat or falling OBV says the
advance is happening on thinner participation, which is worth knowing.

The optional moving average gives you something to measure the slope against,
since the raw level cannot be compared to anything.
""",
        pitfalls="""
The sign function throws away magnitude: a close +0.01% counts exactly the same
as +5%.  A single enormous volume day permanently shifts the whole subsequent
series.  And because index and ETF volume responds to creation/redemption
mechanics rather than only to directional demand, OBV is noticeably less
meaningful on ETFs than on single stocks.

Undefined for ratio charts, and disabled there.
""",
    ),

    Entry(
        key="volume",
        headline="How many people cared — not what they concluded.",
        intuition="""
Volume is the only series here that is not derived from price, which makes it
the most genuinely independent piece of evidence available.  But it is
directionless: high volume means participation, and participation accompanies
both conviction and panic.

Its proper role is as a **weight on other evidence**.  A breakout on twice the
average volume and the same breakout on half of it are different events, and
nothing in the price series distinguishes them.
""",
        formulas=(
            (r"\text{relative volume} = \frac{V_t}{\mathrm{SMA}_N(V)}",
             "Volume is only interpretable against its own recent average — which "
             "is what the optional moving average line is for."),
        ),
        usage="""
Compare each bar to the moving average rather than to any absolute figure.  Look
for expansion in the direction of the move (confirmation), and for a move
happening on contracting volume (a move nobody is participating in).  Volume
drying up in a pullback within an uptrend is a constructive sign; volume
expanding into a pullback is not.
""",
        pitfalls="""
Volume has strong calendar seasonality — day of week, month end, and especially
index rebalances and options expiry, where enormous prints reflect mechanical
flows and carry no directional information whatsoever.  Half-days around
holidays likewise.

For ETFs, volume is only part of the story because creation and redemption
happen off-exchange.  And split adjustment rescales historical volume, so very
long histories are not internally consistent.  Undefined for ratio charts.
""",
    ),
]}


def entry_for(key: str) -> Entry | None:
    return ENTRIES.get(key)
