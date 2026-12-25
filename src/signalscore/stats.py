"""Sharpe ratios of monthly results, and what chance makes of them: a block bootstrap of whole years."""
import math

import numpy as np

from .config import BLOCK, DRAWS, SEED


def resamples(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Circular block bootstrap: ``draws`` rows of ``n`` months."""
    starts = np.random.default_rng(seed).integers(0, n, (draws, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def sharpe(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Sharpe ratio a year of monthly results."""
    x = np.asarray(x, dtype=float)
    return np.sqrt(12) * x.mean(axis=axis) / x.std(axis=axis)


def sharpe_draws(x: np.ndarray, picks: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return sharpe(x[resamples(len(x)) if picks is None else picks], axis=1)


def summary(value: float, draws: np.ndarray, null: float = 0.0) -> dict[str, float]:
    """Estimate, 90% interval, and the one-sided p-value: the share of draws that are not above ``null``."""
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return {"estimate": float(value), "lo90": float(lo), "hi90": float(hi), "p": float((draws <= null).mean())}


def level(x) -> dict[str, float]:
    """The Sharpe ratio of one book."""
    return summary(sharpe(x), sharpe_draws(x))


def gap(x, y) -> dict[str, float]:
    """The Sharpe ratio of the first book minus that of the second, the same months drawn for both. With several books
    in columns, the average over the pairs."""
    x, y = (np.asarray(z, dtype=float).reshape(len(z), -1) for z in (x, y))
    picks, pairs = resamples(len(x)), range(x.shape[1])
    draws = np.mean([sharpe_draws(x[:, k], picks) - sharpe_draws(y[:, k], picks) for k in pairs], axis=0)
    return summary(np.mean(sharpe(x) - sharpe(y)), draws)
