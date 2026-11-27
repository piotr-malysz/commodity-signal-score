from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SeasonalPattern:
    strong_months: frozenset[int]
    weak_months: frozenset[int]

    def __post_init__(self) -> None:
        months = self.strong_months | self.weak_months
        if not all(1 <= month <= 12 for month in months):
            raise ValueError("months must be between 1 and 12")
        if self.strong_months & self.weak_months:
            raise ValueError("a month cannot be both strong and weak")


def _pattern(strong: set[int], weak: set[int]) -> SeasonalPattern:
    return SeasonalPattern(frozenset(strong), frozenset(weak))


SEASONAL_PATTERNS: dict[str, SeasonalPattern] = {
    "UNG": _pattern({11, 12, 1, 2}, {4, 5, 6, 7}),
    "USO": _pattern({4, 5, 6, 7, 8}, {10, 11, 12, 1}),
    "GLD": _pattern({1, 2, 8, 9, 10, 11}, {4, 5, 6, 7}),
    "SLV": _pattern({1, 2, 8, 9, 10, 11}, {4, 5, 6, 7}),
    "DBA": _pattern({5, 6, 7, 8}, {10, 11, 12, 1}),
}
DEFAULT_PATTERN = _pattern({1, 2, 11, 12}, {6, 7, 8})


def seasonal_pattern_for(symbol: str) -> SeasonalPattern:
    return SEASONAL_PATTERNS.get(symbol.upper(), DEFAULT_PATTERN)


def estimate_seasonal_pattern(close: pd.Series, n_months: int = 4) -> SeasonalPattern:
    if not 1 <= n_months <= 6:
        raise ValueError("n_months must be between 1 and 6")
    returns = np.log(close).diff().dropna()
    by_month = returns.groupby(returns.index.month).mean()
    if len(by_month) < 12:
        raise ValueError("estimating seasonality needs data for all 12 calendar months")
    ranked = by_month.sort_values()
    weak = ranked.iloc[:n_months]
    strong = ranked.iloc[-n_months:]
    return SeasonalPattern(
        strong_months=frozenset(int(month) for month in strong[strong > 0].index),
        weak_months=frozenset(int(month) for month in weak[weak < 0].index),
    )


def seasonal_bias(dates: pd.DatetimeIndex, pattern: SeasonalPattern) -> pd.Series:
    months = dates.month
    bias = np.select(
        [months.isin(sorted(pattern.strong_months)), months.isin(sorted(pattern.weak_months))],
        [1, -1],
        default=0,
    )
    return pd.Series(bias, index=dates, dtype=int)
