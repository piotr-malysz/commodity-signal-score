from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def synthetic_ohlcv(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=n)
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, n)))
    volume = rng.integers(100_000, 1_000_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=index
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return synthetic_ohlcv()


@pytest.fixture(scope="session")
def long_ohlcv() -> pd.DataFrame:
    return synthetic_ohlcv(n=1800, seed=1)


@pytest.fixture
def flat_signals() -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=12)
    return pd.DataFrame(
        {
            "Open": 100.0,
            "High": 100.5,
            "Low": 99.5,
            "Close": 100.0,
            "atr": 1.0,
            "size": 1.0,
            "valid": True,
            "long_entry": False,
            "short_entry": False,
            "long_exit": False,
            "short_exit": False,
        },
        index=index,
    )
