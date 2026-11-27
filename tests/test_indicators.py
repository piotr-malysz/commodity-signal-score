from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodity_swing import indicators as ind


def reference_wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    delta = np.diff(close)
    avg_gain = delta[:period].clip(min=0).mean()
    avg_loss = (-delta[:period]).clip(min=0).mean()
    out = np.full(len(close), np.nan)
    out[period] = 100 - 100 / (1 + avg_gain / avg_loss)
    for i in range(period + 1, len(close)):
        avg_gain = (avg_gain * (period - 1) + max(delta[i - 1], 0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-delta[i - 1], 0)) / period
        out[i] = 100 - 100 / (1 + avg_gain / avg_loss)
    return out


def test_rsi_matches_reference_wilder(ohlcv: pd.DataFrame) -> None:
    close = ohlcv["Close"]
    expected = reference_wilder_rsi(close.to_numpy(), 14)
    actual = ind.rsi(close, 14).to_numpy()
    assert np.isnan(actual[:14]).all()
    np.testing.assert_allclose(actual[14:], expected[14:], rtol=0, atol=1e-9)


def test_rsi_edge_cases() -> None:
    index = pd.bdate_range("2024-01-01", periods=40)
    rising = pd.Series(np.arange(1.0, 41.0), index=index)
    flat = pd.Series(10.0, index=index)
    assert (ind.rsi(rising, 14).dropna() == 100).all()
    assert (ind.rsi(flat, 14).dropna() == 50).all()


def test_wilder_smooth_short_series_is_all_nan() -> None:
    assert ind.wilder_smooth(pd.Series([1.0, 2.0, 3.0]), 5).isna().all()


def test_cci_matches_rolling_mean_absolute_deviation(ohlcv: pd.DataFrame) -> None:
    high, low, close = ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
    typical = (high + low + close) / 3
    mad = typical.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    expected = (typical - typical.rolling(20).mean()) / (0.015 * mad)
    pd.testing.assert_series_equal(ind.cci(high, low, close, 20), expected, check_names=False)


def test_obv_accumulates_signed_volume() -> None:
    close = pd.Series([10.0, 11.0, 10.5, 10.5, 12.0])
    volume = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0])
    assert ind.obv(close, volume).tolist() == [0.0, 200.0, -100.0, -100.0, 400.0]


def test_atr_uses_true_range(ohlcv: pd.DataFrame) -> None:
    high, low, close = ohlcv["High"], ohlcv["Low"], ohlcv["Close"]
    tr = ind.true_range(high, low, close)
    assert tr.iloc[0] == pytest.approx(high.iloc[0] - low.iloc[0])
    atr = ind.atr(high, low, close, 14)
    assert atr.iloc[13] == pytest.approx(tr.iloc[:14].mean())
    assert atr.iloc[14] == pytest.approx((atr.iloc[13] * 13 + tr.iloc[14]) / 14)


def test_ichimoku_cloud_is_displaced(ohlcv: pd.DataFrame) -> None:
    high, low = ohlcv["High"], ohlcv["Low"]
    cloud = ind.ichimoku(high, low)
    assert cloud["senkou_b"].first_valid_index() == ohlcv.index[ind.ICHIMOKU_WARMUP - 1]
    i = 200
    window = slice(i - ind.DISPLACEMENT - ind.SENKOU_B_PERIOD + 1, i - ind.DISPLACEMENT + 1)
    expected = (high.iloc[window].max() + low.iloc[window].min()) / 2
    assert cloud["senkou_b"].iloc[i] == pytest.approx(expected)
    assert (cloud["cloud_high"].dropna() >= cloud["cloud_low"].dropna()).all()
