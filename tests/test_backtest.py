from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodity_swing import (
    Backtester,
    CommoditySwingModel,
    ExitReason,
    InsufficientDataError,
    Side,
    StrategyConfig,
)
from commodity_swing.backtest import stop_or_target_hit

NO_COST = StrategyConfig(cost_per_side=0.0)


def set_cell(frame: pd.DataFrame, row: int, **values: object) -> None:
    for column, value in values.items():
        frame.iloc[row, frame.columns.get_loc(column)] = value


@pytest.mark.parametrize(
    ("side", "bar", "expected"),
    [
        (Side.LONG, (9.0, 10.0, 8.0), (9.0, ExitReason.STOP)),
        (Side.LONG, (10.0, 12.5, 9.4), (9.5, ExitReason.STOP)),
        (Side.LONG, (10.0, 12.5, 9.8), (12.0, ExitReason.TARGET)),
        (Side.LONG, (12.3, 12.6, 12.1), (12.3, ExitReason.TARGET)),
        (Side.LONG, (10.0, 11.0, 9.8), None),
        (Side.SHORT, (11.0, 11.0, 10.0), (11.0, ExitReason.STOP)),
        (Side.SHORT, (10.0, 10.2, 7.5), (8.0, ExitReason.TARGET)),
        (Side.SHORT, (10.0, 10.2, 9.0), None),
    ],
)
def test_stop_or_target_hit(side, bar, expected) -> None:
    open_, high, low = bar
    stop, target = (9.5, 12.0) if side is Side.LONG else (10.5, 8.0)
    assert stop_or_target_hit(side, open_, high, low, stop, target) == expected


def test_entry_fills_at_next_open_and_exits_at_target(flat_signals: pd.DataFrame) -> None:
    set_cell(flat_signals, 2, long_entry=True)
    set_cell(flat_signals, 3, Open=101.0, High=101.5)
    set_cell(flat_signals, 6, High=104.5)
    result = Backtester(NO_COST).run(flat_signals)
    trade = result.trades.iloc[0]
    assert result.total_trades == 1
    assert trade["entry_date"] == flat_signals.index[3]
    assert trade["entry_price"] == 101.0
    assert trade["exit_price"] == 104.0
    assert trade["reason"] == "TARGET"
    assert result.total_return == pytest.approx(104.0 / 101.0 - 1)


def test_gap_through_stop_fills_at_open(flat_signals: pd.DataFrame) -> None:
    set_cell(flat_signals, 2, short_entry=True)
    set_cell(flat_signals, 5, Open=103.0, High=103.5, Low=102.5, Close=103.0)
    trade = Backtester(NO_COST).run(flat_signals).trades.iloc[0]
    assert trade["side"] == "SHORT"
    assert trade["exit_price"] == 103.0
    assert trade["reason"] == "STOP"


def test_time_exit_after_max_hold(flat_signals: pd.DataFrame) -> None:
    set_cell(flat_signals, 1, long_entry=True)
    config = StrategyConfig(min_hold_days=2, max_hold_days=3, cost_per_side=0.0)
    trade = Backtester(config).run(flat_signals).trades.iloc[0]
    assert trade["reason"] == "TIME"
    assert trade["hold_days"] == 4
    assert trade["exit_date"] == flat_signals.index[5]


def test_signal_exit_waits_for_min_hold(flat_signals: pd.DataFrame) -> None:
    set_cell(flat_signals, 1, long_entry=True)
    flat_signals["long_exit"] = True
    config = StrategyConfig(min_hold_days=3, max_hold_days=10, cost_per_side=0.0)
    trade = Backtester(config).run(flat_signals).trades.iloc[0]
    assert trade["reason"] == "SIGNAL"
    assert trade["hold_days"] == 4


def test_open_position_is_closed_at_end(flat_signals: pd.DataFrame) -> None:
    set_cell(flat_signals, 8, long_entry=True)
    set_cell(flat_signals, 11, Close=100.8)
    result = Backtester(NO_COST).run(flat_signals)
    trade = result.trades.iloc[-1]
    assert trade["reason"] == "END"
    assert trade["exit_price"] == 100.8
    assert result.equity.iloc[-1] == pytest.approx(1 + (100.8 / 100.0 - 1))


def test_costs_are_charged_on_both_sides(flat_signals: pd.DataFrame) -> None:
    set_cell(flat_signals, 2, long_entry=True)
    set_cell(flat_signals, 6, High=103.5)
    result = Backtester(StrategyConfig(cost_per_side=0.001)).run(flat_signals)
    assert result.trades.iloc[0]["pnl"] == pytest.approx(0.03 - 0.002)


def test_missing_columns_raise(flat_signals: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="atr"):
        Backtester().run(flat_signals.drop(columns="atr"))


def test_insufficient_data_raises(ohlcv: pd.DataFrame) -> None:
    with pytest.raises(InsufficientDataError):
        CommoditySwingModel(ohlcv.iloc[:60], "UNG").backtest()


def test_backtest_is_internally_consistent(ohlcv: pd.DataFrame) -> None:
    config = StrategyConfig()
    result = CommoditySwingModel(ohlcv, "UNG", config).backtest()
    trades = result.trades
    assert result.total_trades > 0
    assert np.prod(1 + trades["pnl"]) - 1 == pytest.approx(result.total_return)
    assert (
        trades["entry_date"].iloc[1:].to_numpy() > trades["exit_date"].iloc[:-1].to_numpy()
    ).all()
    assert (trades["hold_days"] <= config.max_hold_days + 1).all()
    signal_exits = trades[trades["reason"] == "SIGNAL"]
    assert (signal_exits["hold_days"] >= config.min_hold_days + 1).all()
    assert 0 <= result.exposure <= 1
    assert result.max_drawdown <= 0


def test_costs_lower_returns_without_changing_trades(ohlcv: pd.DataFrame) -> None:
    cheap = CommoditySwingModel(ohlcv, "UNG", StrategyConfig(cost_per_side=0.0)).backtest()
    costly = CommoditySwingModel(ohlcv, "UNG", StrategyConfig(cost_per_side=0.002)).backtest()
    assert cheap.total_trades == costly.total_trades
    assert costly.total_return < cheap.total_return


def test_by_side_splits_trades(ohlcv: pd.DataFrame) -> None:
    result = CommoditySwingModel(ohlcv, "UNG").backtest()
    sides = result.by_side()
    assert list(sides.index) == ["LONG", "SHORT"]
    assert sides["trades"].sum() == result.total_trades
    combined = (1 + sides["compounded_return"]).prod() - 1
    assert combined == pytest.approx(result.total_return)


@pytest.mark.parametrize(("direction", "side"), [("long", "LONG"), ("short", "SHORT")])
def test_single_direction_trades_one_side(ohlcv: pd.DataFrame, direction: str, side: str) -> None:
    config = StrategyConfig(direction=direction, min_score=4)
    trades = CommoditySwingModel(ohlcv, "UNG", config).backtest().trades
    assert not trades.empty
    assert (trades["side"] == side).all()


def test_by_side_without_trades(flat_signals: pd.DataFrame) -> None:
    sides = Backtester().run(flat_signals).by_side()
    assert (sides["trades"] == 0).all()
    assert sides["profit_factor"].isna().all()


def test_summary_contains_all_metrics(ohlcv: pd.DataFrame) -> None:
    summary = CommoditySwingModel(ohlcv, "UNG").backtest().summary()
    assert set(summary) == {
        "total_trades",
        "win_rate",
        "avg_return",
        "total_return",
        "annualized_return",
        "buy_hold_return",
        "profit_factor",
        "max_drawdown",
        "sharpe",
        "exposure",
    }
