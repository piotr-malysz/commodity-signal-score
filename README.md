# commodity-signal-score

Should a commodity book wait until its signals agree, or add them up?

The swing model with which this repository began opened a position only when season, volume and three Ichimoku conditions
all pointed the same way. This version keeps those signals and asks whether waiting for agreement is worth it: with 27
futures, a trend and a carry signal next to the season and the chart, and years that no rule has seen.

## What is tested

The rules below were fixed on 2001–2019. The years 1981–2001 and those from 2020 are scored once, by
`signalscore run`, which refuses a second run.

| | Hypothesis | It holds if |
|---|---|---|
| H1 | The calendar earns after costs | Sharpe ratio of the season alone above zero, one-sided p < 5% |
| H2 | The score of trend, season and carry beats the trend alone | difference of the Sharpe ratios above zero, p < 5% |
| **H3** | **Adding up beats waiting until all agree** (main test) | the same, on average over the five combinations of three or four signals |
| H4 | The strength of a signal says more than its vote | the same, score against votes |
| H5 | Waiting costs what a formula for independent signals says | share of the Sharpe ratio left within 0.15 of the formula, and nearer to it than to 1 |
| H6 | The score beats the rule with the best past, picked anew every January | difference above zero, p < 5% |
| H7 | A stop at 2 ATR, filled at its price, helps the score | the same, on front contracts with highs and lows |

## Run it

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
signalscore data                       # snapshots of the prices, compared with results/data.csv
signalscore run --sample research      # about 20 seconds
pytest
```
