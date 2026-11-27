from __future__ import annotations

import pandas as pd
import pytest

from commodity_swing import DataError, load_csv, prepare_ohlcv


def test_flattens_yfinance_multiindex(ohlcv: pd.DataFrame) -> None:
    wide = ohlcv.copy()
    wide.columns = pd.MultiIndex.from_product([wide.columns, ["UNG"]], names=["Price", "Ticker"])
    pd.testing.assert_frame_equal(prepare_ohlcv(wide), prepare_ohlcv(ohlcv))


def test_rejects_multiple_tickers(ohlcv: pd.DataFrame) -> None:
    wide = pd.concat({"UNG": ohlcv, "USO": ohlcv}, axis=1).swaplevel(axis=1)
    with pytest.raises(DataError, match="more than one ticker"):
        prepare_ohlcv(wide)


def test_rejects_missing_columns(ohlcv: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="Volume"):
        prepare_ohlcv(ohlcv.drop(columns="Volume"))


def test_rejects_empty_frame() -> None:
    with pytest.raises(DataError, match="empty"):
        prepare_ohlcv(pd.DataFrame())


def test_sorts_and_drops_duplicate_dates(ohlcv: pd.DataFrame) -> None:
    messy = pd.concat([ohlcv.iloc[::-1], ohlcv.iloc[[5]]])
    clean = prepare_ohlcv(messy)
    assert clean.index.is_monotonic_increasing
    assert clean.index.is_unique
    assert len(clean) == len(ohlcv)


def test_repairs_inconsistent_bars_and_drops_bad_prices(ohlcv: pd.DataFrame) -> None:
    broken = ohlcv.copy()
    broken.iloc[10, broken.columns.get_loc("High")] = broken["Close"].iloc[10] * 0.9
    broken.iloc[20, broken.columns.get_loc("Close")] = 0.0
    clean = prepare_ohlcv(broken)
    assert (clean["High"] >= clean[["Open", "Close", "Low"]].max(axis=1)).all()
    assert (clean["Low"] <= clean[["Open", "Close"]].min(axis=1)).all()
    assert broken.index[20] not in clean.index


def test_load_csv_roundtrip(ohlcv: pd.DataFrame, tmp_path) -> None:
    path = tmp_path / "prices.csv"
    ohlcv.to_csv(path)
    loaded = load_csv(path)
    pd.testing.assert_frame_equal(loaded, prepare_ohlcv(ohlcv), check_freq=False)
