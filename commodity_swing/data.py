from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
PRICE_COLUMNS = ("Open", "High", "Low", "Close")


class DataError(ValueError):
    pass


def prepare_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    if data is None or data.empty:
        raise DataError("input data is empty")

    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    if frame.columns.duplicated().any():
        raise DataError("data contains more than one ticker; pass a single symbol")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataError(f"missing required columns: {missing}")

    try:
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index))
    except (TypeError, ValueError) as exc:
        raise DataError("index must contain dates") from exc

    frame = frame.loc[:, list(REQUIRED_COLUMNS)].astype(float)
    frame.columns.name = None
    frame.index.name = "Date"
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.dropna(subset=list(PRICE_COLUMNS))
    frame["Volume"] = frame["Volume"].fillna(0.0)
    frame = frame[(frame[list(PRICE_COLUMNS)] > 0).all(axis=1)]

    prices = frame[list(PRICE_COLUMNS)]
    frame["High"] = prices.max(axis=1)
    frame["Low"] = prices.min(axis=1)
    if frame.empty:
        raise DataError("no valid rows after cleaning")
    return frame


def download_ohlcv(symbol: str, period: str = "5y") -> pd.DataFrame:
    data = yf.download(symbol, period=period, auto_adjust=True, progress=False, threads=False)
    if data is None or data.empty:
        raise DataError(f"no data downloaded for {symbol}")
    return prepare_ohlcv(data)


def load_csv(path: str | Path) -> pd.DataFrame:
    return prepare_ohlcv(pd.read_csv(path, index_col=0, parse_dates=True))
