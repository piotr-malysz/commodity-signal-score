# Commodity Swing Model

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
    walkforward.py   walk-forward optimization and out-of-sample evaluation
    model.py         high-level model facade
    report.py        text reports
    cli.py           command-line interface
tests/               pytest suite
```

## Known limitations

- The hard-coded seasonal months were chosen with hindsight, which flatters single backtests.
  Use walk-forward mode to judge the strategy.
- Walk-forward folds are independent: a position still open at the end of a test window is
  closed there.
- Short positions ignore borrow fees, and leveraged sizing above 1.0 ignores financing costs.
- Futures-based ETFs such as UNG and USO lose value over time from roll costs that are already in
  their prices. This favors the short side, so compare long and short trades separately.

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
