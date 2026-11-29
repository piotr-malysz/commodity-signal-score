"""Random-entry benchmark: is the entry timing better than chance?

The strategy's entries are replaced by entries on randomly chosen valid bars,
with the same number of long and short entry signals and the same exits,
stops, targets, holding limits, sizing and costs. Repeating this gives the
distribution of results that the exit and risk rules produce on their own;
the share of random runs that do at least as well as the strategy is a
one-sided p-value for the entry signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import Backtester, BacktestResult
from .config import StrategyConfig


@dataclass(frozen=True)
class BenchmarkResult:
    strategy: BacktestResult
    random_sharpe: np.ndarray
    random_return: np.ndarray

    @property
    def p_sharpe(self) -> float:
        valid = self.random_sharpe[np.isfinite(self.random_sharpe)]
        if not np.isfinite(self.strategy.sharpe) or valid.size == 0:
            return float("nan")
        return float((1 + np.sum(valid >= self.strategy.sharpe)) / (1 + valid.size))

    @property
    def p_return(self) -> float:
        return float(
            (1 + np.sum(self.random_return >= self.strategy.total_return))
            / (1 + self.random_return.size)
        )

    def summary(self) -> dict[str, float]:
        return {
            "strategy_sharpe": self.strategy.sharpe,
            "random_sharpe_median": float(np.nanmedian(self.random_sharpe)),
            "random_sharpe_q95": float(np.nanquantile(self.random_sharpe, 0.95)),
            "p_sharpe": self.p_sharpe,
            "strategy_return": self.strategy.total_return,
            "random_return_median": float(np.median(self.random_return)),
            "p_return": self.p_return,
            "draws": int(self.random_return.size),
        }


def random_entry_benchmark(
    signals: pd.DataFrame, config: StrategyConfig, symbol: str = "", draws: int = 500, seed: int = 0
) -> BenchmarkResult:
    if draws < 1:
        raise ValueError("draws must be at least 1")
    engine = Backtester(config)
    strategy = engine.run(signals, symbol)
    valid = np.flatnonzero(signals["valid"].to_numpy(dtype=bool))
    n_long = int(signals["long_entry"].sum())
    n_short = int(signals["short_entry"].sum())
    rng = np.random.default_rng(seed)
    sharpe = np.empty(draws)
    total = np.empty(draws)
    shuffled = signals.copy()
    for k in range(draws):
        picks = rng.choice(valid, size=min(n_long + n_short, valid.size), replace=False)
        long_entry = np.zeros(len(signals), dtype=bool)
        short_entry = np.zeros(len(signals), dtype=bool)
        long_entry[picks[:n_long]] = True
        short_entry[picks[n_long:]] = True
        shuffled["long_entry"] = long_entry
        shuffled["short_entry"] = short_entry
        result = engine.run(shuffled, symbol)
        sharpe[k] = result.sharpe
        total[k] = result.total_return
    return BenchmarkResult(strategy, sharpe, total)


def format_benchmark(result: BenchmarkResult) -> str:
    s = result.summary()
    sharpe = (
        f"  Sharpe:       strategy {s['strategy_sharpe']:.2f} | "
        f"random median {s['random_sharpe_median']:.2f}, "
        f"95th pct {s['random_sharpe_q95']:.2f} | p = {s['p_sharpe']:.3f}"
    )
    total = (
        f"  Total return: strategy {s['strategy_return']:.1%} | "
        f"random median {s['random_return_median']:.1%} | p = {s['p_return']:.3f}"
    )
    title = f"Random-entry benchmark ({s['draws']} draws, same exits, stops, sizing and costs)"
    return "\n".join([title, sharpe, total])
