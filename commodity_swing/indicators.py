from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

TRADING_DAYS = 252
TENKAN_PERIOD = 9
KIJUN_PERIOD = 26
SENKOU_B_PERIOD = 52
DISPLACEMENT = 26
ICHIMOKU_WARMUP = SENKOU_B_PERIOD + DISPLACEMENT


def wilder_smooth(values: pd.Series, period: int) -> pd.Series:
    result = pd.Series(np.nan, index=values.index, dtype=float)
    mask = values.notna().to_numpy()
    if not mask.any():
        return result
    start = int(mask.argmax())
    seed_end = start + period
    if seed_end > len(values):
        return result
    result.iloc[seed_end - 1] = values.iloc[start:seed_end].mean()
    result.iloc[seed_end:] = values.iloc[seed_end:].to_numpy(dtype=float)
    return result.ewm(alpha=1 / period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    avg_gain = wilder_smooth(delta.clip(lower=0), period)
    avg_loss = wilder_smooth((-delta).clip(lower=0), period)
    value = 100 - 100 / (1 + avg_gain / avg_loss)
    value = value.where(avg_loss != 0, 100.0)
    value = value.where((avg_gain != 0) | (avg_loss != 0), 50.0)
    return value.where(avg_gain.notna())


def cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    typical = (high + low + close) / 3
    mean = typical.rolling(period).mean()
    mad = pd.Series(np.nan, index=typical.index, dtype=float)
    if len(typical) >= period:
        windows = sliding_window_view(typical.to_numpy(dtype=float), period)
        deviations = np.abs(windows - windows.mean(axis=1, keepdims=True)).mean(axis=1)
        mad.iloc[period - 1 :] = deviations
    return (typical - mean) / (0.015 * mad.replace(0, np.nan))


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    previous = close.shift(1)
    ranges = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1)
    return ranges.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return wilder_smooth(true_range(high, low, close), period)


def realized_volatility(close: pd.Series, period: int = 20) -> pd.Series:
    returns = np.log(close).diff()
    return returns.rolling(period).std() * np.sqrt(TRADING_DAYS)


def _midpoint(high: pd.Series, low: pd.Series, period: int) -> pd.Series:
    return (high.rolling(period).max() + low.rolling(period).min()) / 2


def ichimoku(high: pd.Series, low: pd.Series) -> pd.DataFrame:
    tenkan = _midpoint(high, low, TENKAN_PERIOD)
    kijun = _midpoint(high, low, KIJUN_PERIOD)
    senkou_a = ((tenkan + kijun) / 2).shift(DISPLACEMENT)
    senkou_b = _midpoint(high, low, SENKOU_B_PERIOD).shift(DISPLACEMENT)
    span = pd.concat([senkou_a, senkou_b], axis=1)
    return pd.DataFrame(
        {
            "tenkan": tenkan,
            "kijun": kijun,
            "senkou_a": senkou_a,
            "senkou_b": senkou_b,
            "cloud_high": span.max(axis=1, skipna=False),
            "cloud_low": span.min(axis=1, skipna=False),
        }
    )
