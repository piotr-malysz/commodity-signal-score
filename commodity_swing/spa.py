"""Data-snooping check: is the best rule in the grid better than cash once the search is accounted
for?

A grid search picks the parameter set with the best backtest, and the best of many noisy backtests
looks good by chance. White's (2000) Reality Check and Hansen's (2005) test for Superior Predictive
Ability (SPA) ask whether the best rule beats a benchmark after accounting for the whole universe
of rules that were tried. Both resample the daily excess returns of every rule jointly with the
stationary bootstrap of Politis and Romano (1994), which keeps the cross-correlation between rules
and the serial dependence within them. Sullivan, Timmermann and White (1999) and Park and Irwin
(2005) apply the same tests to technical trading rules.

The benchmark is cash (a zero daily return), so ``d_k,t`` is the daily return of rule ``k`` net of
costs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from .backtest import Backtester
from .config import StrategyConfig
from .data import prepare_ohlcv
from .seasonality import SeasonalPattern, seasonal_pattern_for
from .signals import compute_signals
from .walkforward import DEFAULT_GRID

TRADING_DAYS = 252


@dataclass(frozen=True)
class SPAResult:
    returns: pd.DataFrame
    best: str
    best_sharpe: float
    p_naive: float
    p_reality_check: float
    p_spa: float
    draws: int
    block: float

    def summary(self) -> dict[str, float | str | int]:
        return {
            "rules": self.returns.shape[1],
            "days": self.returns.shape[0],
            "best_rule": self.best,
            "best_sharpe": self.best_sharpe,
            "p_naive": self.p_naive,
            "p_reality_check": self.p_reality_check,
            "p_spa": self.p_spa,
            "draws": self.draws,
            "mean_block": self.block,
        }


def grid_returns(
    data: pd.DataFrame,
    symbol: str,
    config: StrategyConfig,
    grid: Mapping[str, Sequence[object]] = DEFAULT_GRID,
    pattern: SeasonalPattern | None = None,
) -> pd.DataFrame:
    """Daily net returns of every parameter set in ``grid``, one column per rule."""
    frame = prepare_ohlcv(data)
    pattern = pattern or seasonal_pattern_for(symbol)
    names = list(grid)
    cols = {}
    for values in product(*(grid[n] for n in names)):
        cfg = replace(config, **dict(zip(names, values, strict=True)))
        signals = compute_signals(frame, cfg, pattern)
        result = Backtester(cfg).run(signals, symbol)
        label = ", ".join(f"{n}={v}" for n, v in zip(names, values, strict=True))
        cols[label] = result.equity.pct_change()
    return pd.DataFrame(cols).dropna(how="all").fillna(0.0)


def stationary_bootstrap_indices(
    n: int, mean_block: float, draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Stationary-bootstrap index arrays: geometric blocks with mean ``mean_block``, wrapping."""
    p = 1.0 / mean_block
    idx = np.empty((draws, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, draws)
    new_block = rng.random((draws, n)) < p
    starts = rng.integers(0, n, (draws, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def buy_hold_returns(data: pd.DataFrame, index: pd.Index) -> pd.Series:
    """Daily return of holding the ETF, aligned with the rule returns."""
    close = prepare_ohlcv(data)["Close"]
    return close.pct_change().reindex(index).fillna(0.0)


def spa_test(
    returns: pd.DataFrame,
    draws: int = 1000,
    mean_block: float = 10.0,
    seed: int = 0,
    benchmark: pd.Series | None = None,
) -> SPAResult:
    """Reality Check and consistent SPA p-values for the best rule against cash or ``benchmark``."""
    d = returns.to_numpy(float)
    if benchmark is not None:
        d = d - benchmark.reindex(returns.index).fillna(0.0).to_numpy(float)[:, None]
    n, k = d.shape
    if n < 50 or k < 1:
        raise ValueError("need at least 50 days and one rule")
    mean = d.mean(axis=0)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, mean_block, draws, rng)
    boot = np.stack([d[i].mean(axis=0) for i in idx])  # draws x k
    root_n = np.sqrt(n)
    omega = np.sqrt(n) * boot.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.nan)

    v = root_n * mean.max()
    v_star = root_n * (boot - mean).max(axis=1)
    p_rc = float((1 + np.sum(v_star >= v)) / (1 + draws))

    t_stat = np.nanmax(np.maximum(root_n * mean / omega, 0.0))
    threshold = -np.sqrt(2.0 * np.log(np.log(n)))
    g = np.where(root_n * mean / omega >= threshold, mean, 0.0)
    t_star = np.nanmax(np.maximum(root_n * (boot - g) / omega, 0.0), axis=1)
    p_spa = float((1 + np.sum(t_star >= t_stat)) / (1 + draws))

    best = int(np.argmax(mean))
    sd = d[:, best].std(ddof=1)
    best_sharpe = float(mean[best] / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")
    z = root_n * mean[best] / omega[best]
    p_naive = float(0.5 * math.erfc(z / math.sqrt(2.0))) if np.isfinite(z) else float("nan")
    label = str(returns.columns[best])
    return SPAResult(returns, label, best_sharpe, p_naive, p_rc, p_spa, draws, mean_block)


def format_spa(result: SPAResult, against: str = "cash") -> str:
    s = result.summary()
    lines = [
        f"Data-snooping check (best rule of the grid against {against}, stationary bootstrap)",
        f"  rules tried:            {s['rules']} over {s['days']} days",
        f"  best rule:              {s['best_rule']}",
        f"  Sharpe ratio of its excess over {against}: {s['best_sharpe']:.2f}",
        f"  p-value, that rule alone (ignores the search): {s['p_naive']:.3f}",
        f"  p-value, White Reality Check:                  {s['p_reality_check']:.3f}",
        f"  p-value, Hansen SPA:                           {s['p_spa']:.3f}",
        f"  ({s['draws']} bootstrap draws, mean block {s['mean_block']:g} days)",
    ]
    return "\n".join(lines)
