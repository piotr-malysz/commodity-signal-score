from __future__ import annotations

import pandas as pd

from . import indicators as ind
from .config import StrategyConfig
from .seasonality import SeasonalPattern, seasonal_bias

WARMUP_COLUMNS = (
    "rsi",
    "cci",
    "obv_ma_prev",
    "atr",
    "size",
    "tenkan",
    "kijun",
    "cloud_high",
    "cloud_low",
    "close_lag",
)


def position_size(close: pd.Series, config: StrategyConfig) -> pd.Series:
    volatility = ind.realized_volatility(close, config.vol_period)
    raw = config.target_vol / volatility.replace(0, float("nan"))
    return raw.clip(config.min_size, config.max_size)


def bull_conditions(frame: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    close = frame["Close"]
    return pd.DataFrame(
        {
            "rsi_oversold": frame["rsi"] <= config.rsi_oversold,
            "cci_oversold": frame["cci"] <= config.cci_oversold,
            "seasonal_strong": frame["seasonal"] > 0,
            "obv_rising": frame["obv"] > frame["obv_ma_prev"],
            "tenkan_above_kijun": frame["tenkan"] > frame["kijun"],
            "above_cloud": close > frame["cloud_high"],
            "chikou_bullish": close > frame["close_lag"],
        }
    )


def bear_conditions(frame: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    close = frame["Close"]
    return pd.DataFrame(
        {
            "rsi_overbought": frame["rsi"] >= config.rsi_overbought,
            "cci_overbought": frame["cci"] >= config.cci_overbought,
            "seasonal_weak": frame["seasonal"] < 0,
            "obv_falling": frame["obv"] < frame["obv_ma_prev"],
            "tenkan_below_kijun": frame["tenkan"] < frame["kijun"],
            "below_cloud": close < frame["cloud_low"],
            "chikou_bearish": close < frame["close_lag"],
        }
    )


def compute_signals(
    data: pd.DataFrame, config: StrategyConfig, pattern: SeasonalPattern
) -> pd.DataFrame:
    close, high, low = data["Close"], data["High"], data["Low"]

    frame = data.copy()
    frame["rsi"] = ind.rsi(close, config.rsi_period)
    frame["cci"] = ind.cci(high, low, close, config.cci_period)
    frame["obv"] = ind.obv(close, data["Volume"])
    frame["obv_ma_prev"] = frame["obv"].rolling(config.obv_ma_period).mean().shift(1)
    frame["atr"] = ind.atr(high, low, close, config.atr_period)
    frame["size"] = position_size(close, config)
    frame["seasonal"] = seasonal_bias(frame.index, pattern)
    frame = frame.join(ind.ichimoku(high, low))
    frame["close_lag"] = close.shift(ind.DISPLACEMENT)
    frame["valid"] = frame[list(WARMUP_COLUMNS)].notna().all(axis=1)

    frame["long_exit"] = (
        (close < frame["kijun"]) | (close < frame["cloud_low"]) | (frame["seasonal"] < 0)
    )
    frame["short_exit"] = (
        (close > frame["kijun"]) | (close > frame["cloud_high"]) | (frame["seasonal"] > 0)
    )

    frame["bull_score"] = bull_conditions(frame, config).sum(axis=1)
    frame["bear_score"] = bear_conditions(frame, config).sum(axis=1)

    allow_long = config.direction in ("both", "long")
    allow_short = config.direction in ("both", "short")
    long_setup = (frame["bull_score"] >= config.min_score) & ~frame["long_exit"] & frame["valid"]
    short_setup = (frame["bear_score"] >= config.min_score) & ~frame["short_exit"] & frame["valid"]
    long_setup &= allow_long
    short_setup &= allow_short
    frame["long_entry"] = long_setup & ~short_setup
    frame["short_entry"] = short_setup & ~long_setup
    return frame
