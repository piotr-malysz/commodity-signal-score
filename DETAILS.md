# commodity-swing-model: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Quick start](#quick-start) · [Walk-forward analysis](#walk-forward-analysis) · [Strategy](#strategy) · [Execution model](#execution-model) · [Metrics](#metrics) · [Development](#development) · [Project layout](#project-layout) · [Known limitations](#known-limitations) · [References](#references) · [Acknowledgements](#acknowledgements)

A research backtester for swing trading commodity ETFs (UNG, USO, GLD, SLV, DBA and others).
It scores each bar with On-Balance Volume, Ichimoku and a monthly seasonality bias,
and manages positions with ATR-based stops, volatility-targeted sizing and holding-period limits.

> This project is for research and education only. It is not investment advice.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
commodity-swing --symbol UNG --period 5y
```

Run from a CSV file with `Date,Open,High,Low,Close,Volume` columns instead of downloading:

```bash
commodity-swing --symbol UNG --csv data/ung.csv
```

Use it from Python:

```python
from commodity_swing import CommoditySwingModel, StrategyConfig, download_ohlcv, format_report

data = download_ohlcv("UNG", period="5y")
model = CommoditySwingModel(data, "UNG", StrategyConfig(min_score=5, atr_stop_mult=2.0))
result = model.backtest()

print(format_report(result))
result.trades
result.equity
result.summary()
result.by_side()
```

## Walk-forward analysis

A single backtest over the whole history is optimistic, because the seasonal months and the
default parameters were picked with hindsight. Walk-forward mode removes that bias:

```bash
commodity-swing --symbol UNG --walk-forward
commodity-swing --symbol GLD --walk-forward --direction long
commodity-swing --symbol UNG --walk-forward --train-years 5 --rolling --objective calmar
```

For every fold it:

1. Takes a training window (anchored from the first bar, or rolling with `--rolling`).
2. Estimates the strong and weak months from the training window only. A month is strong when
   its average daily log return ranks in the top `--seasonal-months` and is positive, and weak
   when it ranks in the bottom group and is negative.
3. Grid-searches `min_score`, `atr_stop_mult` and `atr_target_mult` on the training window and
   keeps the best set by `--objective` (`sharpe`, `calmar` or `total_return`). Sets with fewer
   than `--min-trades` training trades are ignored unless none qualify.
4. Trades the next `--test-years` with the chosen settings. Indicators are warmed up on earlier
   data, so the test window starts trading on its first bar.

The test windows are chained into one out-of-sample equity curve and compared with the fixed
model (default parameters and hard-coded seasonal months) over the same period. Without
downloading a CSV, walk-forward mode uses the full available history (`--period max`).

```python
from commodity_swing import WalkForwardConfig, download_ohlcv, walk_forward

config = WalkForwardConfig(train_years=4, test_years=1, grid={"min_score": (3, 4, 5)})
result = walk_forward(download_ohlcv("UNG", "max"), "UNG", config=config)
result.folds_frame()
result.out_of_sample.summary()
result.baseline.summary()
```

## Strategy

Each bar gets a bull score and a bear score from five conditions:

| Bull condition          | Bear condition           |
|-------------------------|--------------------------|
| Seasonally strong month | Seasonally weak month    |
| OBV above its 10-day MA | OBV below its 10-day MA  |
| Tenkan above Kijun      | Tenkan below Kijun       |
| Close above the cloud   | Close below the cloud    |
| Close above close[t-26] | Close below close[t-26]  |

A position is opened when a score reaches `min_score` (5 by default, so all five conditions) and the matching
exit rule is not already true, so the model never enters a trade it would immediately close.

Earlier versions also scored RSI at or below 35 (above 65 for shorts) and CCI at or below -100 (above 100).
These oversold and overbought readings almost never occur while price is above the cloud with Tenkan above
Kijun: in a 6,000-session simulation RSI took part in none of the entries and CCI in about 1%, so the seven-point
score was in practice the five trend and seasonal conditions. They were removed; `indicators.rsi` and
`indicators.cci` remain available.

### Random-entry benchmark

`--benchmark N` (or `random_entry_benchmark` in Python) reruns the backtest N times with the entries moved to
random valid bars, keeping the number of long and short entry signals, the exits, stops, targets, holding
limits, sizing and costs. The share of random runs that match or beat the strategy is a one-sided p-value for
the entry timing; a strategy whose edge comes from the exit and risk rules alone will not beat it.

```bash
commodity-swing --symbol UNG --period max --benchmark 500
```

`direction` limits which side is traded: `both` (default), `long` or `short`. On the command line
use `--direction long`. It works in walk-forward mode too, and can be part of the grid, for
example `grid={"direction": ("both", "long")}`.

Exits, in order of priority:

1. Stop loss at `atr_stop_mult x ATR` and take profit at `atr_target_mult x ATR`, checked
   intraday on every bar. Gaps through a level fill at the open. If both levels fall inside one
   bar, the stop is assumed to come first.
2. Signal exit after `min_hold_days`: close crosses Kijun, leaves the cloud on the wrong side, or
   the season turns against the position.
3. Time exit after `max_hold_days`.
4. Any open position is closed at the last available close.

### Data-snooping check

The walk-forward mode picks the best of 27 parameter sets on each training window, and the best of many noisy
backtests looks good by chance. `--spa N` asks whether the best rule of the grid beats a benchmark once the whole
search is accounted for, with White's (2000) Reality Check and Hansen's (2005) test for Superior Predictive Ability.
Both resample the daily returns of all 27 rules jointly with the stationary bootstrap (Politis and Romano 1994,
mean block 10 days). Sullivan, Timmermann and White (1999) and Park and Irwin (2005) apply the same tests to
technical trading rules, and Park and Irwin (2007) find that most earlier evidence of profitable technical rules
does not survive such checks.

```bash
commodity-swing --symbol GLD --period max --spa 1000
```

Full history of each ETF to December 2026, both directions, default costs:

| ETF | best rule vs cash: Sharpe | Reality Check p | SPA p | best rule vs buy-and-hold: Sharpe of excess | Reality Check p | SPA p |
|---|---:|---:|---:|---:|---:|---:|
| GLD | 0.52 | 0.089 | 0.037 | -0.25 | 0.967 | 1.000 |
| SLV | 0.33 | 0.300 | 0.227 | -0.23 | 0.925 | 1.000 |
| USO | 0.27 | 0.302 | 0.382 | 0.10 | 0.430 | 0.434 |
| DBA | 0.12 | 0.737 | 0.681 | -0.09 | 0.840 | 1.000 |
| UNG | -0.15 | 0.944 | 1.000 | 0.36 | 0.090 | 0.083 |

- **No rule beats holding the ETF.** The only rule that beats cash after the search is in gold, and it does so by
  being long a rising market: against buy-and-hold its excess Sharpe ratio is negative.
- **UNG is the exception that proves the roll cost.** Holding UNG lost money through contango, so a rule that is
  often short beats it (excess Sharpe 0.36), but not significantly once the search is counted (SPA p = 0.08).
- The p-value of the best rule taken alone is always smaller than the corrected ones; for GLD against cash it is
  0.008 against 0.037-0.089. That gap is the data-snooping bias.

## Execution model

- Signals are computed on the close of bar `t` and filled at the open of bar `t + 1`.
- Position size is `target_vol / realized_vol`, clipped to `[min_size, max_size]`.
- Costs are charged per side as a fraction of notional (`cost_per_side`, 5 bps by default).
- Indicators need about 78 bars of warm-up because of the displaced Ichimoku cloud.

## Metrics

`BacktestResult` exposes trades, a daily mark-to-market equity curve and these metrics: total and
annualized return, buy-and-hold return over the same window, win rate, average trade, profit
factor, maximum drawdown, Sharpe ratio and time in market. `by_side()` reports trades, win rate,
average trade, compounded return, profit factor and average holding period separately for long
and short trades.

## Development

```bash
pytest
ruff check .
ruff format --check .
```

## Project layout

```
commodity_swing/
    config.py        strategy parameters with validation
    data.py          download, CSV loading and OHLCV cleaning
    indicators.py    RSI, CCI, OBV, ATR, volatility, Ichimoku
    seasonality.py   hard-coded and estimated monthly seasonal patterns
    signals.py       entry and exit conditions
    backtest.py      execution engine and result metrics
    benchmark.py     random-entry benchmark for the entry signals
    spa.py           data-snooping check: Reality Check and SPA over the parameter grid
    walkforward.py   walk-forward optimization and out-of-sample evaluation
    model.py         high-level model facade
    report.py        text reports
    cli.py           command-line interface
tests/               pytest suite
```

## Known limitations

- Across five ETFs no rule of the grid beats buy-and-hold after the data-snooping correction (see above).
- The hard-coded seasonal months were chosen with hindsight, which flatters single backtests.
  Use walk-forward mode to judge the strategy.
- Walk-forward folds are independent: a position still open at the end of a test window is
  closed there.
- Short positions ignore borrow fees, and leveraged sizing above 1.0 ignores financing costs.
- Futures-based ETFs such as UNG and USO lose value over time from roll costs that are already in
  their prices. This favors the short side, so compare long and short trades separately.

## References

- Hansen P. R. (2005), A test for superior predictive ability, Journal of Business and Economic Statistics 23(4),
  365-380.
- Park C.-H., Irwin S. H. (2005), A reality check on technical trading rule profits in US futures markets, NCR-134
  Conference on Applied Commodity Price Analysis, Forecasting, and Market Risk Management.
- Park C.-H., Irwin S. H. (2007), What do we know about the profitability of technical analysis?, Journal of
  Economic Surveys 21(4), 786-826.
- Politis D. N., Romano J. P. (1994), The stationary bootstrap, Journal of the American Statistical Association
  89(428), 1303-1313.
- Sullivan R., Timmermann A., White H. (1999), Data-snooping, technical trading rule performance, and the bootstrap,
  Journal of Finance 54(5), 1647-1691.
- White H. (2000), A reality check for data snooping, Econometrica 68(5), 1097-1126.

## Acknowledgements

This project was inspired by the freeCodeCamp.org course
[Algorithmic Trading - Machine Learning & Quant Strategies Course with Python](https://www.youtube.com/watch?v=9Y3yaoi9rUQ)
taught by Lachezar ([course code](https://github.com/Luchkata/Algorithmic_Trading_Machine_Learning)).
The course works with S&P 500 and NASDAQ stocks and covers an unsupervised-learning strategy, a
sentiment-based strategy and an intraday strategy that combines a GARCH volatility model with
technical indicators.

Starting from the ideas in that course, the author rebuilt the approach for commodity ETFs and
multi-day swing trades, adding seasonal patterns per commodity, the Ichimoku cloud, OBV
confirmation, and volatility-adjusted position sizing.
