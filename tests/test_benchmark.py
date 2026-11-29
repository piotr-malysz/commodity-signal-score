from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodity_swing import (
    StrategyConfig,
    compute_signals,
    random_entry_benchmark,
    seasonal_pattern_for,
)
from commodity_swing.benchmark import format_benchmark


def test_random_entries_keep_entry_counts_and_give_valid_p_values(long_ohlcv: pd.DataFrame) -> None:
    config = StrategyConfig(min_score=4)
    signals = compute_signals(long_ohlcv, config, seasonal_pattern_for("UNG"))
    result = random_entry_benchmark(signals, config, "UNG", draws=40, seed=1)
    assert result.random_return.shape == (40,)
    assert 0 < result.p_return <= 1
    assert np.isnan(result.p_sharpe) or 0 < result.p_sharpe <= 1
    assert "Random-entry benchmark" in format_benchmark(result)
    again = random_entry_benchmark(signals, config, "UNG", draws=40, seed=1)
    np.testing.assert_array_equal(result.random_return, again.random_return)


def test_benchmark_rejects_zero_draws(ohlcv: pd.DataFrame) -> None:
    config = StrategyConfig()
    signals = compute_signals(ohlcv, config, seasonal_pattern_for("UNG"))
    with pytest.raises(ValueError):
        random_entry_benchmark(signals, config, draws=0)
