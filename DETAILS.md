# commodity-signal-score: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Data](#data) · [Signals and rules](#signals-and-rules) · [What waiting costs](#what-waiting-costs) · [Hypotheses](#hypotheses) · [Method](#method) · [Results](#results) · [After the scoring](#after-the-scoring) · [What this means for a portfolio manager](#what-this-means-for-a-portfolio-manager) · [Limitations](#limitations) · [Related literature](#related-literature) · [Files](#files) · [Usage](#usage) · [References](#references) · [Acknowledgements](#acknowledgements)

The swing model with which this repository began opened a position only when five conditions agreed: a strong month of
the calendar, volume, and three readings of the Ichimoku chart. Many traders work like that, one signal has to confirm
the other. A portfolio manager with the same signals would rather give each of them a weight and add them up. Which of
the two is better for a commodity book, what exactly does waiting cost, and does the calendar deserve its place?

## Data

| Series | What it is | Source |
|---|---|---|
| Prices by contract | the held contract, the next one and the one that shows the carry, from 1970 to 28 March 2024 | [pysystemtrade](https://github.com/robcarver17/pysystemtrade/tree/bbf5cf823e16be1cca27493a94099eb8cf33f6e7/data/futures/multiple_prices_csv), commit bbf5cf8 |
| Front contracts | open, high, low, close and volume, from June 2000 to 23 December 2026 | Yahoo Finance |

- **Markets.** 27 by contract: WTI and Brent crude oil, heating oil, gasoline, gasoil, natural gas; gold, silver,
  copper, platinum, palladium; corn, Chicago and Kansas wheat, soybeans, soybean meal and oil, oats, rice; sugar, cocoa,
  cotton, orange juice; live cattle, feeder cattle, lean hogs, milk. A calendar needs ten years of prices, so only 9 of
  them have every signal in January 1981, 24 in August 2001 and 27 in 2024. Yahoo has 21: no Brent, gasoil, oats, rice,
  cocoa, orange juice and milk, but coffee.
- **Prices** are prepared as in [commodity-loss-fatigue](https://github.com/piotr-malysz/commodity-loss-fatigue): one
  close a day, the last of the afternoon where there are hourly prices; on a roll the return of the new contract; closes
  that are locked at the daily limit are skipped, because nobody can trade there, and their move is paid at the next
  free close. A limit is recognised by moves that repeat to the tick in the half years before and after the day, so this
  step sees later prices; what the past alone gives is under [After the scoring](#after-the-scoring).
- **Highs and lows** exist only for the front contracts. Each day is scaled by its close, so that a roll makes no jump.
- **A market takes part** if it had prices on 45 of the last 61 sessions, at most a fifth of them unchanged, and every
  signal. All rules therefore choose from the same markets.
- **Costs** are those of [commodity-sleeve-pl](https://github.com/piotr-malysz/commodity-sleeve-pl): a round trip costs
  6 basis points of the value in energy and metals, 8 in grains and livestock, 10 in softs. A trade pays half of it, a
  roll all of it.
- **Snapshots.** Every file is stored on the first download and its SHA-256 is in [results/data.csv](results/data.csv).
  Nothing is redistributed.

## Signals and rules

| Signal | What is read at the end of a month | Scale |
|---|---|---|
| Trend | the sign of the past 252 sessions | -1 or 1 |
| Season | how much more the market earned in the coming month of the calendar than in all months, on average over all earlier years, at least ten | rank across the markets, -1 to 1 |
| Carry | the slope between the held contract and its neighbour, a year, mean of 21 sessions | rank across the markets, -1 to 1 |
| Chart | three conditions of Ichimoku: Tenkan against Kijun, the close against the cloud, the close against the one 26 sessions ago | their mean, -1 to 1 |
| Volume | on-balance volume against its mean of ten sessions; front contracts only | -1 or 1 |

| Rule | Position | Number |
|---|---|---|
| Alone | one signal | 4 |
| Score | the books of the signals, each at the same risk, added up by strength | 11 |
| Votes | the same, but each signal only says long or short | 11 |
| All agree | long or short where every signal says so, nothing elsewhere | 11 |
| All but one | the same where at most one signal is against it, for three or four signals | 5 |
| Veto | the trend, closed where it stands against an outer fifth of the season (Baltas 2016\*) | 1 |

Eleven is the number of ways to pick two, three or four signals out of four; together these are 43 rules. Every position
is in proportion to 1 / volatility, and every month the whole book is set to 10% volatility a year, measured on what
today's positions did over the past 252 sessions. Signals are read at the close of the last session of a month and
traded at the next close.

## What waiting costs

Take k signals that say long or short, each as often as the other and independent of each other. Every one that points
the same way as a position adds the same small amount a to its expected return.

- **Votes added up.** The position is the sum of the votes, V, and its expected result is a × V². On average that is a ×
  k, at a risk of √k. The Sharpe ratio goes with a × √k.
- **All must agree.** The book trades in 2^(1 - k) of the cases and then expects a × k, at a risk of the root of 2^(1 -
  k). The Sharpe ratio goes with a × k × 2^((1 - k) / 2).
- **What is left by waiting** is the ratio of the two, √k × 2^((1 - k) / 2). Put differently, waiting for k signals is
  as good as adding up k² × 2^(1 - k) of them.

| Signals that have to agree | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Share of the Sharpe ratio left | 1.00 | 0.87 | 0.71 | 0.56 | 0.43 |
| Worth so many signals added up | 2.00 | 2.25 | 2.00 | 1.56 | 1.13 |
| Share left if one may be against it | | 0.87 | 0.95 | 0.91 | 0.82 |

- **A second signal can wait for free.** With two votes the sum is either 2, 0 or -2, so adding up and waiting are the
  same book.
- **The third signal is the last one that adds anything.** From the fourth on each new condition makes the book worse,
  although every signal in it is good.
- **Signals that often agree lose less.** If the patterns are counted as they occurred in the data instead of being
  assumed independent, the share for three and four signals goes from 0.83 to 0.88 in every sample.

`theory.py` counts all 2^k patterns and gives the same numbers. On simulated markets with planted independent signals
the books of this study keep what the formula says.

## Hypotheses

The research sample runs from August 2001 to December 2019. The holdout is what lies before it, January 1981 to July
2001, and the years from 2020 are an extra check. The rules, the tests and the results of the research sample were
committed and pushed first ([7257fec](../../commit/7257fecf63ef50c83088232d46678c01817572fb)). Until then only the
number of markets with known signals had been counted in the other years. Each sample was scored once: the code refuses
a second run, and [.scored_holdout](results/.scored_holdout) and [.scored_later](results/.scored_later) record commit
and time.

| | Hypothesis | It holds if |
|---|---|---|
| H1 | The calendar earns after costs | the Sharpe ratio of the season alone is above zero, one-sided test at 5% |
| H2 | The score of trend, season and carry beats the trend alone | the difference of the Sharpe ratios is above zero, same test |
| **H3** | **Adding up beats waiting until all agree** (main test) | the same for score against all agree, on average over the five combinations of three or four signals |
| H4 | The strength of a signal says more than its vote | the same for score against votes |
| H5 | Waiting costs what the formula says | the share of the Sharpe ratio left, all agree against votes in the same five combinations, is within 0.15 of the formula and nearer to it than to 1 |
| H6 | The score of trend, season and carry beats the rule with the best past | the difference to a book that picks the best of the 43 rules anew every January, from the sixth year on, is above zero, same test |
| H7 | A stop at 2 ATR, filled at its price, helps the score of trend and season | the difference is above zero, same test, on the front contracts |

With effects as large as in the research sample the tests had a chance of 47% to 92% to pass in the holdout and of 17%
to 39% from 2020. For the main test it was 91% and 39%, and with an effect half as large 45% and 17%.

## Method

**Results** are monthly, after costs. Sharpe ratios are for a year.

**Chance.** Intervals and p-values come from a circular block bootstrap: 5,000 draws of blocks of twelve months, the
same months for both sides of a comparison.

**The search.** White's (2000) Reality Check and Hansen's (2005) SPA test ask whether the best of the 43 rules beats the
trend once all of them are counted.

**Placebo.** The calendar of each market is given to another one, 500 times at random. If the season is a property of
the market, the real book has to beat these.

**Stops.** A stop lies 2 ATR (14 sessions, Wilder's smoothing) from the close at which the position was opened, and the
market is entered again at the next month end. It is filled at its price, or at the open after a gap; a tenth of an ATR
worse; or at the close of the next session.

**The swing model** is the old one, moved to 21 futures: each market alone, signals at the close, filled at the next
open, five conditions of which three, four or five have to agree, a stop of 1.5, 2 or 3 ATR and a target of 2, 3 or 4
ATR, out after 30 sessions at the latest. Its strong months are now learned from earlier years; before, they had been
chosen by hand. The best of its 27 settings is picked every January by its past.

**A second program,** written separately from the raw files on, gives the same months for ten of the books in all three
samples, to within a millionth of the capital.

## Results

| | Test | Research sample | Holdout | From 2020 | Holds? |
|---|---|---|---|---|---|
| H1 | the calendar, Sharpe ratio | 0.61 (0.13 to 1.08), p = 0.018 | -0.03 (-0.42 to 0.37), p = 0.544 | 0.26 (-0.46 to 1.07), p = 0.300 | no |
| H2 | score minus trend | +0.36 (-0.02 to 0.78), p = 0.062 | -0.16 (-0.47 to 0.17), p = 0.788 | -0.10 (-0.82 to 0.71), p = 0.577 | no |
| **H3** | **score minus all agree** | +0.25 (0.11 to 0.40), p = 0.002 | +0.16 (0.00 to 0.33), p = 0.052 | -0.45 (-0.94 to 0.05), p = 0.931 | **not proven** |
| H4 | score minus votes | +0.13 (0.06 to 0.21), p = 0.001 | +0.10 (0.00 to 0.20), p = 0.048 | -0.08 (-0.30 to 0.19), p = 0.717 | not proven, see below |
| H5 | share left by waiting, formula 0.83 | 0.86 (0.65 to 1.04) | 0.93 (0.73 to 1.12) | 1.34 (0.92 to 2.25) | no |
| H6 | score minus the rule with the best past | +0.26 (0.08 to 0.49), p = 0.002 | +0.17 (-0.16 to 0.51), p = 0.189 | +0.13 (-0.11 to 0.50), p = 0.185 | not proven |
| H7 | stop at 2 ATR minus no stop | +0.28 (0.02 to 0.54), p = 0.038 | | +0.12 (-0.30 to 0.47), p = 0.325 | not proven |

In brackets 90% intervals. H7 runs to December 2026. H4 is the only claim that passed in the holdout, and with five
independent tests at 5% chance alone brings a pass in more than one case out of five. It does not pass (p = 0.18) when
price limits are recognised without later prices ([After the scoring](#after-the-scoring)), so it counts as not proven.

![Every hypothesis in every sample](figures/hypotheses.png)

### The books

| Sharpe ratio after costs | Research sample | Holdout | From 2020 | Yahoo, 2001 to 2019 | Yahoo, from 2020 |
|---|---|---|---|---|---|
| Trend | 0.73 | 0.93 | 0.74 | 0.39 | 0.60 |
| Season | 0.61 | -0.03 | 0.26 | 0.58 | -0.09 |
| Carry | 0.57 | 0.41 | 0.43 | | |
| Chart | 0.26 | 0.57 | 0.83 | 0.33 | 0.77 |
| Volume | | | | -0.67 | -0.03 |
| Trend + season + carry: score | 1.09 | 0.76 | 0.64 | | |
| votes | 0.94 | 0.69 | 0.88 | | |
| all but one agree | 0.78 | 0.63 | 0.26 | | |
| all agree | 0.87 | 0.59 | 1.55 | | |
| Trend + season + carry + chart: score | 1.05 | 0.91 | 1.13 | | |
| votes | 0.91 | 0.80 | 1.23 | | |
| all but one agree | 0.86 | 0.68 | 0.91 | | |
| all agree | 0.66 | 0.76 | 1.77 | | |
| Trend with a veto by the season | 0.94 | 0.82 | 0.69 | 0.80 | 0.44 |

![Results of four books](figures/results.png)

- **Trend, carry and chart earned in every sample,** the season did not. Volume, which only Yahoo has, lost in both.
- **The season is independent, and that is not enough.** Its results had a correlation of -0.02, -0.11 and -0.26 with
  those of the trend. A signal that earns nothing dilutes the others however little it has to do with them: in the
  holdout the score with the season had 0.76, the trend alone 0.93.
- **The veto** lifted the trend from 0.73 to 0.94 in the research sample and lowered it from 0.93 to 0.82 and from 0.74
  to 0.69 in the other two.

### Adding up or waiting

![What is left of the Sharpe ratio once a book waits](figures/waiting.png)

| Share of the Sharpe ratio of the votes | Formula | Research sample | Holdout | From 2020 |
|---|---|---|---|---|
| Two signals agree, six pairs | 1.00 | 0.97 (0.89 to 1.05) | 0.97 (0.86 to 1.05) | 0.99 (0.92 to 1.13) |
| All three agree, four combinations | 0.87 | 0.90 (0.71 to 1.06) | 0.92 (0.73 to 1.09) | 1.31 (0.93 to 2.09) |
| All four agree | 0.71 | 0.73 (0.39 to 0.99) | 0.95 (0.68 to 1.27) | 1.44 (0.85 to 2.85) |
| Two of three agree | 0.87 | 0.88 (0.74 to 1.03) | 0.88 (0.72 to 1.02) | 0.61 (0.22 to 0.86) |
| Three of four agree | 0.95 | 0.95 (0.81 to 1.11) | 0.84 (0.61 to 0.99) | 0.74 (0.34 to 1.01) |

- **Two steps.** On average over the five combinations the book that waits had a Sharpe ratio of 0.70 in the research
  sample and 0.66 in the holdout, the votes 0.82 and 0.71, the score 0.95 and 0.81. In the holdout most of the lead came
  from strength, little from adding up.
- **In the holdout the lead is not broad.** Without metals it is -0.08, without livestock +0.02. It is +0.13 at twice
  the costs, +0.18 if every trade is made a week later and +0.14 if the capital stays idle where signals disagree.
- **From 2020 waiting was better,** by 0.45 in 51 months. On the front contracts, without the carry but to December
  2026, the two are level: 0.68 and 0.69.
- **Concentration.** A book that waits for all four signals held 5, 3 and 5 markets on average in the three samples, out
  of 25, 16 and 27, at the same volatility. It saves half of the costs of rolling, because it is smaller.

### The calendar

| | Research sample | Holdout | From 2020 |
|---|---|---|---|
| Sharpe ratio before costs | 0.75 | 0.13 | 0.38 |
| after costs | 0.61 | -0.03 | 0.26 |
| after twice the costs | 0.47 | -0.18 | 0.13 |
| traded a week later | 0.33 | -0.13 | 0.48 |
| learned from the last 20 years only | 0.47 | -0.03 | -0.19 |
| with the calendar of another market, mean of 500 | -0.20 | -0.17 | -0.19 |
| of these as good as the real one | 0% | 26% | 16% |
| Energy, % a year before costs | +1.1 | +2.1 | -0.6 |
| Metals | +2.5 | -2.0 | +1.8 |
| Grains | +0.8 | -0.8 | +1.8 |
| Softs | +2.5 | +0.9 | +1.7 |
| Livestock | +1.4 | +1.3 | -0.2 |

In the research sample everything spoke for the calendar: it earned in all five sectors and none of 500 swapped
calendars did as well. The holdout shows what that was worth. It lost in metals and grains, and what the other sectors
brought did not pay for trades and rolls of 1.8% a year. Its trades cost more than three times as much as those of the
trend in every sample.

### The search

| | Research sample | Holdout | From 2020 |
|---|---|---|---|
| Strongest lead over the trend among 43 rules | trend + season + carry, score | trend + chart, score | all four agree |
| p-value taken alone | 0.049 | 0.320 | below 0.001 |
| Reality Check | 0.304 | 0.858 | 0.129 |
| SPA | 0.205 | 0.807 | 0.016 |
| Rule with the best past, picked every January | 0.50 | 0.72 | 0.51 |
| Score of trend, season and carry in the same months | 0.76 | 0.89 | 0.64 |

Taken alone the best rule of the research sample looks proven, with 43 tries counted it is not, and the holdout agrees
with the count. The true number of tries was larger: a pilot on the research years had tried nine forms of the season
(learned from all earlier years, from the last 20 or 10; as ranks, halves or signs) and a few more ways to use it. From
2020 the SPA test speaks for the book that waits for all four signals, the Reality Check does not. The same book had
been below the trend in both earlier samples.

### Stops

![What a stop adds, by the price of the exit](figures/stops.png)

| Added to the Sharpe ratio of trend + season | Research sample | From 2020 |
|---|---|---|
| 1.5 ATR, filled at the stop | +0.33 (0.05 to 0.62) | +0.06 (-0.52 to 0.54) |
| a tenth of an ATR worse | +0.12 (-0.16 to 0.41) | -0.16 (-0.76 to 0.33) |
| at the next close | +0.13 (-0.17 to 0.42) | -0.06 (-0.64 to 0.40) |
| **2 ATR, filled at the stop** | +0.28 (0.02 to 0.54) | +0.12 (-0.30 to 0.47) |
| a tenth of an ATR worse | +0.11 (-0.14 to 0.37) | -0.05 (-0.48 to 0.31) |
| at the next close | +0.05 (-0.21 to 0.31) | -0.07 (-0.50 to 0.30) |
| 3 ATR, filled at the stop | +0.24 (0.03 to 0.44) | +0.09 (-0.34 to 0.50) |
| a tenth of an ATR worse | +0.13 (-0.08 to 0.32) | -0.01 (-0.45 to 0.39) |
| at the next close | +0.07 (-0.12 to 0.26) | -0.02 (-0.46 to 0.39) |

On simulated markets without memory a stop that is filled at its price is a fair bet, so the engine does not hand out
gains. In the markets it gained, and a tenth of an ATR of slippage took more than half of that back at 2 ATR.
[commodity-loss-fatigue](https://github.com/piotr-malysz/commodity-loss-fatigue) finds the same for trailing stops.

### The swing model on futures

| Sharpe ratio after costs | to December 2019 | 2020 to 2026 |
|---|---|---|
| All five conditions, stop at 2 ATR, target at 3 ATR, from August 2005 | 0.24 (-0.26 to 0.71) | 0.89 (0.15 to 1.50) |
| Setting picked every January by its past, from August 2005 | 0.15 (-0.33 to 0.61) | 0.80 (0.06 to 1.42) |
| No stops, renewed every day: all five agree, from August 2001 | 0.07 (-0.37 to 0.48) | 0.60 (-0.18 to 1.21) |
| at least four | 0.06 (-0.39 to 0.50) | 0.32 (-0.37 to 1.01) |
| at least three | 0.04 (-0.42 to 0.50) | 0.36 (-0.37 to 1.04) |
| votes added up | 0.09 (-0.37 to 0.54) | 0.38 (-0.38 to 1.08) |

Renewed every day, the votes had a Sharpe ratio of 0.42 before costs and 0.09 after them up to 2019. The model came to
life in 2020, like the chart signal in it.

## After the scoring

These questions were asked once the results were known. They describe them; they are no tests.

**What one more vote is worth.**

![Return of a market by the votes of four signals](figures/votes.png)

| Next month of a market, bp | All four short | Three short | Two against two | Three long | All four long |
|---|---|---|---|---|---|
| Holdout | -48 (-74 to -20) | -12 (-34 to 10) | -5 (-29 to 18) | +22 (-3 to 46) | +34 (-5 to 72) |
| Research sample | +1 (-42 to 43) | -12 (-35 to 11) | +12 (-14 to 38) | +33 (5 to 58) | +71 (37 to 104) |
| From 2020 | -18 (-70 to 55) | +35 (1 to 82) | -5 (-79 to 57) | +24 (-35 to 77) | +126 (96 to 157) |
| **All years** | -22 (-47 to 1) | -7 (-23 to 8) | +4 (-13 to 21) | +28 (10 to 45) | +68 (43 to 90) |

*bp: of a position held at 10% volatility a year.* This is the assumption behind the formula, seen in the data. Over all
years the return climbs with every vote. From 2020 it jumps at the last one, which is all it takes for waiting to win.

**Decade by decade.**

| Sharpe ratio after costs | 1981-1990 | 1991-2001 | 2001-2010 | 2011-2019 | 2020-2024 |
|---|---|---|---|---|---|
| Trend | 1.02 | 0.84 | 1.13 | 0.35 | 0.74 |
| Season | -0.06 | 0.01 | 0.74 | 0.46 | 0.26 |
| Carry | 0.24 | 0.58 | 1.13 | 0.14 | 0.43 |
| Chart | 0.94 | 0.19 | 0.83 | -0.30 | 0.83 |
| Score of all four | 1.16 | 0.71 | 1.80 | 0.34 | 1.13 |
| All four agree | 1.19 | 0.41 | 1.27 | 0.04 | 1.77 |
| Adding up minus waiting, as in H3 | +0.01 (-0.24 to 0.27) | +0.28 (0.10 to 0.50) | +0.33 (0.17 to 0.51) | +0.22 (0.02 to 0.46) | -0.45 (-0.94 to 0.05) |

- **Such a stretch is not new.** Waiting was ahead in a quarter of all stretches of 51 months since 1981. The worst one
  for adding up ended in December 1989, at -0.50.
- **Both test samples together,** 298 months, put adding up ahead by 0.06 (-0.11 to 0.23). All 519 months say 0.15 (0.03
  to 0.25), but they include the years on which the rules were made.

**Where the money of the calendar came from.** Its two best half years, July to December of 2008 and of 2014, brought 67
of its 125 points in the research sample; without them its Sharpe ratio is 0.33. For the trend the two best half years
brought a third, and 0.53 is left without them. Was the history too short in the holdout? Only in part: markets with
fewer than 20 years of history had -0.05 in the holdout and -0.15 in the research sample, those with more 0.04 and 0.72.

**Price limits seen from the past alone.** The study recognises a day at the daily limit by moves that repeat to the
tick in the half years before and after it. The exchanges had published their limits, but a later price should not
decide about an earlier day. With the half year before the day alone (`price_limits.csv`):

| | Holdout, as in the study | Holdout, past alone | From 2020, as in the study | From 2020, past alone |
|---|---|---|---|---|
| Labels changed | | 293 | | 7 |
| H1, the calendar | -0.03, p = 0.544 | +0.04, p = 0.434 | 0.26, p = 0.300 | 0.29, p = 0.278 |
| H2, score minus trend | -0.16, p = 0.788 | -0.11, p = 0.703 | -0.10, p = 0.577 | -0.08, p = 0.554 |
| H3, score minus all agree | +0.16, p = 0.052 | +0.10, p = 0.145 | -0.45, p = 0.931 | -0.32, p = 0.897 |
| H4, score minus votes | +0.10, p = 0.048 | +0.04, p = 0.176 | -0.08, p = 0.717 | -0.03, p = 0.623 |

Both leads of the holdout shrink and none is proven. In the research sample they stay (H3 +0.25, H4 +0.15). A table of the
historical limits of the exchanges would settle the labels; it is not in the files.

**The best rule of one sample in another.**

![All rules in two samples](figures/rules.png)

The ranks of the 43 rules in the research sample have a correlation of 0.31 with those in the holdout and of -0.08 with
those from 2020. In the research sample 23 rules beat the trend, in the holdout 3, from 2020 33.

## What this means for a portfolio manager

1. **Count signals, not confirmations.** Three independent signals that have to agree are worth a little more than two
   added up, five are worth one and a half. A process that asks for a fourth and a fifth confirmation throws away what
   its signals know.
2. **Add up by default, at equal risk and by strength.** That is what the arithmetic says, and it was not worse in any
   decade before 2020. It is a default, not an edge: in the test years the lead is not proven, and from 2020 it was
   negative.
3. **Do not pay for the calendar.** It is the signal that is easiest to explain and it had the best test of all in the
   research years. If someone shows a seasonal backtest, ask for another twenty years, for the result without its two
   best half years, and for its trading costs.
4. **Keep the trend at the centre.** It was the only signal near or above 0.7 in every sample. Carry earned less, but
   always. The Ichimoku chart is a faster trend and did better in the test years than in the research years.
5. **Do not hand the book to the rule with the best past.** Its rank says little about the next sample. A fixed score
   was ahead of the picked rule in all three samples, though the lead is not proven outside the research years.
6. **Budget the fill of a stop.** A tenth of an ATR decides whether it helps.
7. **Look at the number of markets.** At the same volatility the book that waits for four signals stands on three to
   five of them.

`signalscore now` shows today's signals and both books side by side. The season is in the table because the question is
about all of them, not as a recommendation.

## Limitations

- **The holdout is older than the research sample.** It shows whether an effect was there before anyone looked, not
  whether it will last. The years after are few.
- **It is also made of other markets.** Energy is nearly missing: heating oil joins in 1990, natural gas and WTI crude
  oil in 2000. A calendar of energy cannot be judged there. In grains, softs, livestock and metals it can.
- **The holdout was new to these rules, not to everything else.** That trends and carry paid in those years was known
  from the literature and from commodity-loss-fatigue. For the calendar published results are kinder than this one, see
  below.
- **The research column flatters the calendar.** Its form was chosen in a pilot on the same years.
- **Several tests at 5% each.** The main one was named in advance. The one pass, H4, would not survive a correction, nor
  price limits that are recognised from the past alone.
- **One source before 2001.** Its prices cannot be checked against a second one there.
- **The second source is not the same book.** It has no carry and holds the front contract; its trend had a Sharpe ratio
  of 0.39 from 2001 to 2019 against 0.73.
- **Daily bars do not show the path within a day.** A fill at the stop is the best case.
- **Costs are assumptions,** and before 2001 they were probably higher. That would hurt the calendar most.
- **Only markets that still trade** are in the files.

## Related literature

Works marked with \* are cited from their abstract or parts of the text.

- **Adding up.** Fernandez-Perez, Fuertes and Miffre (2019) compare ways to combine styles in futures. For 43
  commodities from 1989 to 2017 single styles have Sharpe ratios of 0.16 to 0.59 and their equal sum 0.97, and no
  refined weighting does better. The score of four signals here has 1.05, 0.91 and 1.13.
- **Seasons.** In 24 commodities Keloharju, Linnainmaa and Nyberg (2016)\* find 0.93% a month (t = 1.93) between 1970
  and 2011. Li et al. (2024)\* see most of it in the 1990s and little lately. Butler, Butler and Zawadzki (2026)\* add
  seasonality to a book of 50 futures and raise its Sharpe ratio from 0.80 to 1.04, with a correlation of 0.01 to the
  trend. Kosch and Forsberg (2026)\* test seasonal models on 15 commodities from 2016 to 2024 and prove no gain over
  holding them. The correlation here is as low, but outside the research years the gain is missing.
- **The veto.** Baltas (2016)\* lifts the Sharpe ratio of a commodity trend from 0.71 to 0.81 between 1992 and 2015 by
  closing what stands against the season. In this study that worked in the research sample only.
- **Rules from the chart.** Marshall, Cahan and Cahan (2008)\* try more than 7,000 rules, on-balance volume among them,
  on 15 commodities and conclude that they do not pay on their own. Park and Irwin (2010)\* find profits that survive
  the count of the search in 2 of 17 US futures.
- **An earlier version of this study** tested the swing model on five ETFs ([1495f16](../../tree/1495f16)). No setting
  beat holding them once the search was counted.

## Files

| File in `src/signalscore/` | Holds |
|---|---|
| `config.py` | every choice of the study: markets, samples, signals, costs, test levels |
| `data.py` | snapshots of both sources; the cut at the ends of a sample |
| `dates.py` | when each front contract stopped trading |
| `prices.py` | one close a day, returns across rolls, daily limits, volatility, carry, bars, month ends |
| `signals.py` | trend, season, carry, chart and volume at the month ends |
| `books.py` | from signals to positions: strength, votes, agreement, veto; risk, costs, results |
| `theory.py` | what waiting costs |
| `search.py` | the 43 rules, Reality Check and SPA, the rule with the best past |
| `swing.py` | the swing model with its stops and targets; stops on the score |
| `stats.py` | Sharpe ratios and the block bootstrap |
| `study.py` | the hypotheses on one sample, from data to verdicts |
| `guard.py` | the holdout and the later years are scored once |
| `after.py` | the questions asked after the scoring |
| `now.py` | signals and positions today |
| `figures.py`, `cli.py` | figures, the `signalscore` command |

131 tests run on simulated markets: a planted calendar must be found and a random walk must not be mistaken for one,
independent planted signals must lose by waiting what the formula says, no signal may see the month it is for, a trade
must earn from the close at which it is made, and nothing outside a sample may be read.

## Usage

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q
signalscore data                      # downloads the snapshots into data/ and compares them with results/data.csv
signalscore run --sample research     # 2001-2019, about 20 seconds; can be rerun at will
signalscore run --sample holdout      # refused: scored already
signalscore after                     # by votes, by decade, by rule
signalscore figures
signalscore now                       # signals and positions in every market today
```

The files of pysystemtrade are pinned to a commit and come out the same for everyone. Yahoo corrects its history now and
then; `signalscore data` shows which files differ from those used here.

## References

Baltas (2016), Multi-asset seasonality and trend-following strategies, Bankers, Markets & Investors 140, SSRN 2710334 ·
Butler, Butler and Zawadzki (2026) [10.48550/arXiv.2611.15657](https://doi.org/10.48550/arXiv.2611.15657) ·
Fernandez-Perez, Fuertes and Miffre (2019)
[10.1016/j.jbankfin.2019.05.016](https://doi.org/10.1016/j.jbankfin.2019.05.016) · Hansen (2005)
[10.1198/073500105000000063](https://doi.org/10.1198/073500105000000063) · Keloharju, Linnainmaa and Nyberg (2016)
[10.1111/jofi.12398](https://doi.org/10.1111/jofi.12398) · Kosch and Forsberg (2026)
[10.48550/arXiv.2609.12227](https://doi.org/10.48550/arXiv.2609.12227) · Li, Liu, Miao and Tse (2024)
[10.1016/j.iref.2024.04.038](https://doi.org/10.1016/j.iref.2024.04.038) · Marshall, Cahan and Cahan (2008)
[10.1016/j.jbankfin.2007.12.011](https://doi.org/10.1016/j.jbankfin.2007.12.011) · Park and Irwin (2010)
[10.1002/fut.20435](https://doi.org/10.1002/fut.20435) · White (2000)
[10.1111/1468-0262.00152](https://doi.org/10.1111/1468-0262.00152)

## Acknowledgements

The swing model was inspired by the freeCodeCamp.org course
[Algorithmic Trading - Machine Learning & Quant Strategies Course with Python](https://www.youtube.com/watch?v=9Y3yaoi9rUQ)
taught by Lachezar ([course code](https://github.com/Luchkata/Algorithmic_Trading_Machine_Learning)).
