from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def per_period_sharpe(returns: pd.Series) -> float:
    values = pd.Series(returns, dtype=float).dropna()
    std = values.std(ddof=1)
    if len(values) < 2 or not std > 0:
        return float("nan")
    return float(values.mean() / std)


def expected_max_sharpe(trial_sharpes: Sequence[float]) -> float:
    """Expected maximum Sharpe ratio of N trials whose true Sharpe ratio is zero.

    Bailey and Lopez de Prado (2014), eq. for SR_0: the cross-trial standard deviation of the
    Sharpe ratios times the expected maximum of N standard normal draws.
    """
    sharpes = np.asarray([s for s in trial_sharpes if np.isfinite(s)], dtype=float)
    n = sharpes.size
    if n < 2:
        return 0.0
    spread = float(sharpes.std(ddof=1))
    return spread * (
        (1 - EULER_GAMMA) * _NORMAL.inv_cdf(1 - 1 / n)
        + EULER_GAMMA * _NORMAL.inv_cdf(1 - 1 / (n * math.e))
    )


def deflated_sharpe_ratio(returns: pd.Series, trial_sharpes: Sequence[float]) -> float:
    """Probability that the selected strategy's true Sharpe beats the best of N lucky trials.

    `returns` are the per-period returns of the selected strategy and `trial_sharpes` the per-period
    Sharpe ratios of every candidate that was tried, the selected one included. The statistic
    corrects for selection among the trials, for the sample length and for skewness and kurtosis
    (Bailey and Lopez de Prado 2014). Values above 0.95 are the usual bar.
    """
    values = pd.Series(returns, dtype=float).dropna().to_numpy()
    t = values.size
    sharpe = per_period_sharpe(pd.Series(values))
    if t < 3 or not np.isfinite(sharpe):
        return float("nan")
    z = (values - values.mean()) / values.std(ddof=0)
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    denom = 1 - skew * sharpe + (kurt - 1) / 4 * sharpe**2
    if not denom > 0:
        return float("nan")
    sr0 = expected_max_sharpe(trial_sharpes)
    return float(_NORMAL.cdf((sharpe - sr0) * math.sqrt(t - 1) / math.sqrt(denom)))
