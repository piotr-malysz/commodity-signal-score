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


def seasonal_bias(dates: pd.DatetimeIndex, pattern: SeasonalPattern) -> pd.Series:
    months = dates.month
    bias = np.select(
        [months.isin(sorted(pattern.strong_months)), months.isin(sorted(pattern.weak_months))],
        [1, -1],
        default=0,
    )
    return pd.Series(bias, index=dates, dtype=int)
