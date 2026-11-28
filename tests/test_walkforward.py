from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodity_swing import (
    InsufficientDataError,
    StrategyConfig,
    WalkForwardConfig,
    estimate_seasonal_pattern,
    walk_forward,
)
from commodity_swing.walkforward import fold_windows

SMALL_GRID = {"min_score": (4, 5), "atr_stop_mult": (1.5, 2.0)}
WF = WalkForwardConfig(train_years=3, test_years=1, min_trades=3, grid=SMALL_GRID)


@pytest.fixture(scope="module")
def wf_result(long_ohlcv: pd.DataFrame):
    return walk_forward(long_ohlcv, "UNG", config=WF)


def seasonal_close(drift_by_month: dict[int, float], noise: float, seed: int = 3) -> pd.Series:
    index = pd.bdate_range("2010-01-01", "2019-12-31")
    drift = np.array([drift_by_month.get(month, 0.0) for month in index.month])
    rng = np.random.default_rng(seed)
    returns = drift + rng.normal(0, noise, len(index)) if noise else drift
    return pd.Series(50 * np.exp(np.cumsum(returns)), index=index)


def test_estimate_recovers_injected_seasonality() -> None:
    drift = {month: 0.002 for month in (11, 12, 1, 2)} | {month: -0.002 for month in (4, 5, 6, 7)}
    pattern = estimate_seasonal_pattern(seasonal_close(drift, noise=0.005), n_months=4)
    assert pattern.strong_months == {11, 12, 1, 2}
    assert pattern.weak_months == {4, 5, 6, 7}


def test_estimate_only_keeps_months_with_matching_sign() -> None:
    rising = seasonal_close(dict.fromkeys(range(1, 13), 0.001), noise=0.0)
    pattern = estimate_seasonal_pattern(rising, n_months=4)
    assert len(pattern.strong_months) == 4
    assert pattern.weak_months == frozenset()


def test_estimate_requires_all_months(ohlcv: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="12 calendar months"):
        estimate_seasonal_pattern(ohlcv["Close"].iloc[:100])


def test_fold_windows_anchored_and_rolling() -> None:
    index = pd.bdate_range("2010-01-01", "2016-06-30")
    anchored = fold_windows(index, WalkForwardConfig(train_years=4, test_years=1))
    assert [w.test_start for w in anchored] == list(
        pd.to_datetime(["2014-01-01", "2015-01-01", "2016-01-01"])
    )
    assert all(w.train_start == index[0] for w in anchored)
    assert all(w.train_end == w.test_start for w in anchored)
    assert anchored[-1].test_end == index[-1] + pd.Timedelta(days=1)

    rolling = fold_windows(index, WalkForwardConfig(train_years=4, test_years=1, anchored=False))
    assert [w.train_start for w in rolling] == list(
        pd.to_datetime(["2010-01-01", "2011-01-01", "2012-01-01"])
    )


def test_fold_windows_skip_tiny_test_window() -> None:
    index = pd.bdate_range("2010-01-01", "2014-01-15")
    assert fold_windows(index, WalkForwardConfig(train_years=4)) == []


def test_walk_forward_uses_only_past_data(long_ohlcv: pd.DataFrame, wf_result) -> None:
    assert len(wf_result.folds) >= 3
    cutoff = wf_result.folds[1].window.test_end
    truncated = walk_forward(long_ohlcv[long_ohlcv.index < cutoff], "UNG", config=WF)
    assert len(truncated.folds) == 2
    for full_fold, cut_fold in zip(wf_result.folds[:2], truncated.folds, strict=True):
        assert full_fold.config == cut_fold.config
        assert full_fold.pattern == cut_fold.pattern
        pd.testing.assert_series_equal(full_fold.test.equity, cut_fold.test.equity)
        pd.testing.assert_frame_equal(full_fold.test.trades, cut_fold.test.trades)


def test_out_of_sample_chains_fold_results(wf_result) -> None:
    oos = wf_result.out_of_sample
    expected = np.prod([1 + fold.test.total_return for fold in wf_result.folds]) - 1
    assert oos.total_return == pytest.approx(expected)
    assert oos.total_trades == sum(fold.test.total_trades for fold in wf_result.folds)
    assert oos.equity.index.is_monotonic_increasing
    assert oos.equity.index.is_unique
    assert oos.equity.index[0] >= wf_result.folds[0].window.test_start


def test_baseline_covers_out_of_sample_period(wf_result) -> None:
    oos, baseline = wf_result.out_of_sample, wf_result.baseline
    assert baseline.equity.index[0] == oos.equity.index[0]
    assert baseline.equity.index[-1] == oos.equity.index[-1]
    assert baseline.buy_hold_return == pytest.approx(oos.buy_hold_return)


def test_chosen_parameters_come_from_grid(wf_result) -> None:
    for fold in wf_result.folds:
        assert fold.config.min_score in SMALL_GRID["min_score"]
        assert fold.config.atr_stop_mult in SMALL_GRID["atr_stop_mult"]


def test_folds_frame(wf_result) -> None:
    frame = wf_result.folds_frame()
    assert len(frame) == len(wf_result.folds)
    for column in ("min_score", "atr_stop_mult", "strong", "weak", "train_sharpe", "test_return"):
        assert column in frame.columns


def test_long_only_walk_forward(long_ohlcv: pd.DataFrame) -> None:
    base = StrategyConfig(direction="long")
    result = walk_forward(long_ohlcv, "UNG", base, WF)
    assert all(fold.config.direction == "long" for fold in result.folds)
    assert (result.out_of_sample.trades["side"] == "LONG").all()
    assert (result.baseline.trades["side"] == "LONG").all()


def test_direction_can_be_optimized(long_ohlcv: pd.DataFrame) -> None:
    config = WalkForwardConfig(train_years=3, min_trades=3, grid={"direction": ("both", "long")})
    result = walk_forward(long_ohlcv, "UNG", config=config)
    assert {fold.config.direction for fold in result.folds} <= {"both", "long"}
    assert "direction" in result.folds_frame().columns


def test_falls_back_when_no_parameters_have_enough_trades(long_ohlcv: pd.DataFrame) -> None:
    config = WalkForwardConfig(train_years=3, min_trades=10_000, grid=SMALL_GRID)
    result = walk_forward(long_ohlcv, "UNG", config=config)
    assert len(result.folds) >= 1


def test_needs_enough_history(ohlcv: pd.DataFrame) -> None:
    with pytest.raises(InsufficientDataError):
        walk_forward(ohlcv, "UNG", config=WalkForwardConfig(train_years=4))


@pytest.mark.parametrize(
    "overrides",
    [
        {"objective": "max_profit"},
        {"grid": {"bogus": (1,)}},
        {"grid": {"min_score": ()}},
        {"train_years": 0},
        {"test_years": 0},
        {"min_trades": -1},
    ],
)
def test_invalid_walk_forward_config(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        WalkForwardConfig(**overrides)


def test_folds_report_deflated_sharpe(wf_result) -> None:
    frame = wf_result.folds_frame()
    assert "train_dsr" in frame.columns
    values = frame["train_dsr"].dropna()
    assert ((values >= 0) & (values <= 1)).all()
    assert wf_result.n_trials == 4
