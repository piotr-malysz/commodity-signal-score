from __future__ import annotations

import pandas as pd

from commodity_swing import StrategyConfig, compute_signals, seasonal_pattern_for
from commodity_swing.seasonality import DEFAULT_PATTERN, seasonal_bias
from commodity_swing.signals import WARMUP_COLUMNS

CONFIG = StrategyConfig()
PATTERN = seasonal_pattern_for("UNG")


def test_signals_do_not_use_future_data(ohlcv: pd.DataFrame) -> None:
    columns = [*WARMUP_COLUMNS, "bull_score", "bear_score", "long_entry", "short_entry"]
    full = compute_signals(ohlcv, CONFIG, PATTERN)[columns]
    truncated = compute_signals(ohlcv.iloc[:400], CONFIG, PATTERN)[columns]
    pd.testing.assert_frame_equal(full.iloc[:400], truncated)


def test_entries_never_conflict_with_exit_rules(ohlcv: pd.DataFrame) -> None:
    signals = compute_signals(ohlcv, CONFIG, PATTERN)
    assert not (signals["long_entry"] & signals["long_exit"]).any()
    assert not (signals["short_entry"] & signals["short_exit"]).any()
    assert not (signals["long_entry"] & signals["short_entry"]).any()


def test_no_entries_before_warmup(ohlcv: pd.DataFrame) -> None:
    signals = compute_signals(ohlcv, CONFIG, PATTERN)
    warmup = ~signals["valid"]
    assert warmup.iloc[:77].all()
    assert not (signals["long_entry"] | signals["short_entry"])[warmup].any()


def test_lower_min_score_produces_more_setups(ohlcv: pd.DataFrame) -> None:
    strict = compute_signals(ohlcv, StrategyConfig(min_score=5), PATTERN)
    loose = compute_signals(ohlcv, StrategyConfig(min_score=4), PATTERN)
    strict_count = (strict["long_entry"] | strict["short_entry"]).sum()
    loose_count = (loose["long_entry"] | loose["short_entry"]).sum()
    assert loose_count >= strict_count


def test_direction_filters_entries(ohlcv: pd.DataFrame) -> None:
    both = compute_signals(ohlcv, StrategyConfig(min_score=4), PATTERN)
    long_only = compute_signals(ohlcv, StrategyConfig(min_score=4, direction="long"), PATTERN)
    short_only = compute_signals(ohlcv, StrategyConfig(min_score=4, direction="short"), PATTERN)
    assert both["long_entry"].any()
    assert both["short_entry"].any()
    assert not long_only["short_entry"].any()
    assert not short_only["long_entry"].any()
    assert (long_only["long_entry"] >= both["long_entry"]).all()
    assert (short_only["short_entry"] >= both["short_entry"]).all()
    pd.testing.assert_series_equal(long_only["bull_score"], both["bull_score"])


def test_seasonal_bias_follows_pattern() -> None:
    dates = pd.DatetimeIndex([f"2024-{month:02d}-15" for month in range(1, 13)])
    bias = seasonal_bias(dates, PATTERN).tolist()
    assert bias == [1, 1, 0, -1, -1, -1, -1, 0, 0, 0, 1, 1]


def test_unknown_symbol_uses_default_pattern() -> None:
    assert seasonal_pattern_for("xyz") is DEFAULT_PATTERN
    assert seasonal_pattern_for("ung") is PATTERN
