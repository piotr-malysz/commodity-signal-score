# commodity-swing-model

Does a swing-trading rule on commodity ETFs (On-Balance Volume, Ichimoku and monthly seasonality, with ATR stops and
volatility-targeted sizing) beat holding the ETF once the parameter search is accounted for?

**Answer: no.** Across GLD, SLV, USO, DBA and UNG, no rule of the grid beats buy-and-hold after the data-snooping
correction. The only rule that beats cash is in gold, and it does so by being long a rising market.

## Key results

Full history of each ETF to December 2026, both directions, default costs; the best of 27 parameter sets, tested
with Hansen's SPA (stationary bootstrap over all 27 rules).

| ETF | Best rule vs cash: Sharpe | SPA p | Best rule vs buy-and-hold: excess Sharpe | SPA p |
|---|---:|---:|---:|---:|
| GLD | 0.52 | **0.037** | -0.25 | 1.000 |
| SLV | 0.33 | 0.227 | -0.23 | 1.000 |
| USO | 0.27 | 0.382 | 0.10 | 0.434 |
| DBA | 0.12 | 0.681 | -0.09 | 1.000 |
| UNG | -0.15 | 1.000 | 0.36 | 0.083 |

UNG lost money through contango, so a rule that is often short beats holding it, but not significantly once the
search is counted. For GLD against cash the best rule alone has p = 0.008, against 0.037-0.089 after the
correction: that gap is the data-snooping bias.

![Best rule of the grid against holding the ETF](results/best_rule_vs_hold.png)

*Growth of 1 under the best of the 27 rules and under holding each ETF, daily data to 11 December 2026 (`scripts/best_rule_chart.py`). In USO and UNG the rule ends above holding, but not significantly once the search over 27 rules is counted.*

## How it was done

- **Signals:** a bull and a bear score from five conditions (seasonal month, OBV against its 10-day average, Tenkan
  against Kijun, close against the cloud, close against 26 bars ago); by default all five must agree.
- **Execution:** signals on the close, fills at the next open; ATR stop and target, signal and time exits; size is
  target volatility over realized volatility; 5 bp a side.
- **Out of sample:** walk-forward with the seasonal months and the grid re-estimated on each training window, a
  random-entry benchmark for the entry timing, and White's Reality Check and Hansen's SPA for the whole search.

## More

- [DETAILS.md](DETAILS.md): how to install and run it, the strategy and exits, walk-forward options, the Python API,
  metrics, project layout, known limitations, references and acknowledgements

## Data and licence

Prices are downloaded from Yahoo Finance at run time, or read from a CSV with `--csv`. For research and education
only, not investment advice. Code: MIT.
