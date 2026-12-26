# commodity-signal-score

Trend, carry, the calendar and a chart all say something about a commodity. Should a book wait until they agree, or add
them up?

**Answer: add them up, but do not expect much from it, and leave the calendar out.** Waiting has a price that can be
worked out: where three independent signals have to agree, 87% of the Sharpe ratio of their sum is left, where five have
to agree 56%. In the data adding up was level with waiting in the 1980s, ahead from 1991 to 2019 and behind from 2020 to
2024, and in the years that were kept for the test its lead is not proven. The calendar, once the core of this
repository, earned well in the years on which the rules were made and nothing in the twenty years before.

27 commodity futures. Research sample August 2001 to December 2019; holdout January 1981 to July 2001, scored once,
after the rules had been committed; January 2020 to March 2024 as an extra check, scored once as well.

## Key results

| Claim | Research sample | Holdout | From 2020 | Holds? |
|---|---|---|---|---|
| **Adding up beats waiting** until three or four signals agree (main test) | +0.25 (0.11 to 0.40) | **+0.16** (0.00 to 0.33) | -0.45 (-0.94 to 0.05) | not proven, p = 0.052 |
| **The calendar earns** after costs | 0.61 (0.13 to 1.08) | **-0.03** (-0.42 to 0.37) | 0.26 (-0.46 to 1.07) | no |
| **Trend, season and carry together beat the trend** | +0.36 (-0.02 to 0.78) | **-0.16** (-0.47 to 0.17) | -0.10 (-0.82 to 0.71) | no |
| **The strength of a signal says more than its vote** | +0.13 (0.06 to 0.21) | **+0.10** (0.00 to 0.20) | -0.08 (-0.30 to 0.19) | not proven: p = 0.048, but 0.18 once price limits are recognised from the past alone |
| **Waiting costs what the formula says**, share of the Sharpe ratio left | 0.86, formula 0.83 | **0.93**, formula 0.83 | 1.34, formula 0.83 | no |
| **The score beats the rule with the best past** | +0.26 (0.08 to 0.49) | **+0.17** (-0.16 to 0.51) | +0.13 (-0.11 to 0.50) | not proven |
| **A stop at 2 ATR helps** if it is filled at its price | +0.28 (0.02 to 0.54) | no highs and lows | +0.12 (-0.30 to 0.47) | not proven |

*Sharpe ratios after costs, or differences of two. In brackets 90% intervals. The stop is tested on front contracts, to
December 2026.*

- **What lasted.** The trend of the past year had a Sharpe ratio of 0.73, 0.93 and 0.74 in the three samples, carry
  0.57, 0.41 and 0.43, the Ichimoku chart 0.26, 0.57 and 0.83. In the holdout only 3 of the other 42 rules did better
  than the trend, and none provably.
- **Why the calendar looked good.** More than half of what it earned in the research years, 67 of 125 points, came from
  two half years, July to December of 2008 and of 2014. Its Sharpe ratio was -0.06 in the 1980s and 0.01 from 1991 to
  2001.
- **What one more vote is worth.** As the four signals went from all short to all long, the next month of a market
  brought -22, -7, +4, +28 and +68 basis points over all years, at 10% volatility a year. Every vote counts, not only
  the last one, and that is why adding up works. From 2020 almost only the last one paid. This was asked after the
  scoring.
- **Price limits decide a close call.** Nobody can trade on a day that is locked at the daily limit of the exchange. The
  files do not mark these days, so the code recognises them by moves that repeat to the tick within half a year before
  and after. Without the later half year 293 labels change in the holdout. The lead of adding up falls from 0.16 to 0.10
  (p = 0.15) and that of strength from 0.10 to 0.04. This was asked after the scoring.
- **The best rule of the past is no guide.** The score of trend, season and carry was the best of 43 rules in the
  research years, with 1.09. In the holdout it came 16th, from 2020 38th.
- **A stop lives on its fill.** At 2 ATR it added 0.28 to the Sharpe ratio when filled at the stop, 0.11 when filled a
  tenth of an ATR worse, and 0.05 at the next close. From 2020 it was +0.12, -0.05 and -0.07.
- **The swing model from which this began,** five conditions with an ATR stop and target, had a Sharpe ratio of 0.24
  (-0.26 to 0.71) on 21 futures from August 2005 to 2019 and 0.89 (0.15 to 1.50) from 2020 to 2026.

![What is left of the Sharpe ratio once a book waits](figures/waiting.png)

*Orange: years that were scored once. The formula is for signals that are independent and equally good.*

![Results of four books](figures/results.png)

![Return of a market by the votes of four signals](figures/votes.png)

*In basis points of a position held at 10% volatility a year, with 90% intervals.*

## How it was done

- **Data:** prices of 27 futures contract by contract from the public files of
  [pysystemtrade](https://github.com/robcarver17/pysystemtrade), 1970 to March 2024; front contracts with highs, lows
  and volume from Yahoo Finance as a second source, 2000 to December 2026.
- **Signals** at the end of each month, from what was known by then: the trend of the past year, the season learned from
  all earlier years, carry, and three conditions of the Ichimoku chart. On the front contracts also on-balance volume
  and ATR stops.
- **43 rules:** each signal alone; every combination added up by strength, added up by votes, held only where all agree,
  or where all but one agree; and the trend with a veto by the season. Each book is set to 10% volatility a year and
  pays for its trades and rolls.
- **Tests:** a block bootstrap by the year, White's Reality Check and Hansen's SPA test for the search, calendars that
  are swapped between markets as a placebo, and code that refuses to score the holdout twice.

## Reproduce

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
signalscore data                      # downloads the prices and compares their hashes with results/data.csv
signalscore run --sample research     # about 20 seconds
signalscore figures
signalscore now                       # signals and positions in every market today
```

`signalscore run --sample holdout` is refused: the sample has been scored.

## More

- [DETAILS.md](DETAILS.md): the signals and rules, what waiting costs and why, hypotheses, every result, what it means
  for a portfolio manager, limitations, literature
- [results/](results/README.md): all tables; `verdicts.csv` in each sample holds the tests above

## Data and licence

Prices are downloaded at run time and not redistributed. Code: MIT. Not investment advice.
