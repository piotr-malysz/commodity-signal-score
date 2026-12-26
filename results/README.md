# Results

Written by `signalscore run` and `signalscore after`; read with [DETAILS.md](../DETAILS.md).

| Folder or file | Contents |
|---|---|
| `research/` | August 2001 to December 2019, can be rerun |
| `holdout/` | January 1981 to July 2001, scored once on 25 December 2026 |
| `later/` | January 2020 to March 2024, scored once on the same day |
| `research/yahoo/`, `later/yahoo/` | the front contracts of Yahoo Finance, the second one to December 2026: what needs no carry, the volume, the stops and the swing model |
| `after/` | questions asked after the scoring, for all samples; descriptive |
| `.scored_holdout`, `.scored_later` | the commit and the time of each run |
| `data.csv` | every snapshot: source, first and last day, rows, SHA-256 |

## In each sample folder

| File | Contents |
|---|---|
| `verdicts.csv` | H1 to H7: the Sharpe ratio of the book and of what it is compared with, the difference with 90% interval and one-sided p-value, and whether the hypothesis holds |
| `claims.csv` | the hypotheses that compare books, with the number of months |
| `coverage.csv` | markets: the first month with every signal, months in the sample, volatility |
| `books.csv` | the main books: Sharpe ratio after costs, before them and after two and four times as much; costs, risk, worst month and fall, markets held, correlation with the trend |
| `rules.csv` | the Sharpe ratio of all 43 rules |
| `monthly.csv` | the result of every rule in every month, as a share of the capital |
| `alike.csv` | how often two signals point the same way in a market, and the correlation of their books |
| `waiting.csv`, `waiting_mean.csv` | H5: what is left of the Sharpe ratio of the votes once a book waits, for every combination and on average; `formula_as_seen` uses the patterns of votes as they occurred |
| `calendar.csv` | the season by sector and by month, and with the calendar of another market |
| `snooping.csv` | the best rule against the trend: p-value taken alone, Reality Check, SPA |
| `picked.csv` | H6: the rule with the best past, chosen every January, and its results |
| `robustness.csv` | H1 to H4 with other costs, later trades, idle capital, other forms of the season and the trend, and without one sector at a time |
| `power.csv` | research only: the chance of each test to pass on the other samples |
| `both_samples.csv` | holdout only: the two samples side by side, the size of the change and their average |

In `yahoo/`: `stops.csv` holds what an ATR stop adds by the price at which it is filled (H7), `swing.csv` the swing
model with its best past setting, with its first setting, and without stops.

In `after/`: `by_votes.csv` has the next month of a market by the votes of four signals, `by_years.csv` goes decade by
decade, `pooled.csv` takes both test samples and all years together, `stretches.csv` compares adding up with waiting
in every stretch of 51 months, `by_halves.csv` and `by_memory.csv` ask where the money of the calendar came from,
`rules.csv` and `rank_correlation.csv` hold the 43 rules in all three samples, and `price_limits.csv` repeats H1 to H4
with price limits recognised from the past alone.

Markets are named by their futures: CL WTI crude oil, BZ Brent crude oil, HO heating oil, RB gasoline, GO gasoil, NG
natural gas, GC gold, SI silver, HG copper, PL platinum, PA palladium, ZC corn, ZW Chicago wheat, KE Kansas wheat, ZS
soybeans, ZM soybean meal, ZL soybean oil, ZO oats, ZR rough rice, SB sugar, CC cocoa, KC coffee, CT cotton, OJ orange
juice, LE live cattle, GF feeder cattle, HE lean hogs, DC milk.
