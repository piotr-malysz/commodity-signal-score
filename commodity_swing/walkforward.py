from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from itertools import product
from types import MappingProxyType

import pandas as pd

from .backtest import Backtester, BacktestResult, InsufficientDataError, empty_trades
from .config import StrategyConfig
from .data import prepare_ohlcv
from .seasonality import SeasonalPattern, estimate_seasonal_pattern, seasonal_pattern_for
from .signals import compute_signals
from .stats import deflated_sharpe_ratio, per_period_sharpe

MIN_TEST_BARS = 20
ENGINE_ONLY_FIELDS = (
    "min_hold_days",
    "max_hold_days",
    "atr_stop_mult",
    "atr_target_mult",
    "cost_per_side",
)
DEFAULT_GRID: Mapping[str, tuple[object, ...]] = MappingProxyType(
    {
        "min_score": (4, 5, 6),
        "atr_stop_mult": (1.5, 2.0, 3.0),
        "atr_target_mult": (2.0, 3.0, 4.0),
    }
)


def _calmar(result: BacktestResult) -> float:
    if result.max_drawdown >= 0:
        return float("nan")
    return result.annualized_return / abs(result.max_drawdown)


OBJECTIVES: Mapping[str, Callable[[BacktestResult], float]] = MappingProxyType(
    {
        "sharpe": lambda result: result.sharpe,
        "total_return": lambda result: result.total_return,
        "calmar": _calmar,
    }
)


@dataclass(frozen=True)
class WalkForwardConfig:
    train_years: int = 4
    test_years: int = 1
    anchored: bool = True
    seasonal_months: int = 4
    min_trades: int = 8
    objective: str = "sharpe"
    grid: Mapping[str, Sequence[object]] = field(default_factory=lambda: dict(DEFAULT_GRID))

    def __post_init__(self) -> None:
        if self.train_years < 1 or self.test_years < 1:
            raise ValueError("train_years and test_years must be at least 1")
        if self.min_trades < 0:
            raise ValueError("min_trades must not be negative")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {sorted(OBJECTIVES)}")
        known = {item.name for item in fields(StrategyConfig)}
        unknown = sorted(set(self.grid) - known)
        if unknown:
            raise ValueError(f"unknown grid parameters: {unknown}")
        empty = sorted(name for name, values in self.grid.items() if len(values) == 0)
        if empty:
            raise ValueError(f"grid parameters without values: {empty}")


@dataclass(frozen=True)
class Window:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass(frozen=True)
class Fold:
    number: int
    window: Window
    config: StrategyConfig
    pattern: SeasonalPattern
    train_score: float
    train_trades: int
    test: BacktestResult
    train_dsr: float = float("nan")


@dataclass(frozen=True)
class WalkForwardResult:
    symbol: str
    base_config: StrategyConfig
    objective: str
    parameters: tuple[str, ...]
    folds: list[Fold]
    out_of_sample: BacktestResult
    baseline: BacktestResult
    n_trials: int = 0

    def folds_frame(self) -> pd.DataFrame:
        rows = []
        for fold in self.folds:
            row: dict[str, object] = {
                "fold": fold.number,
                "test_start": fold.window.test_start.date(),
                "test_end": fold.test.equity.index[-1].date(),
            }
            row.update({name: getattr(fold.config, name) for name in self.parameters})
            row["strong"] = _months(fold.pattern.strong_months)
            row["weak"] = _months(fold.pattern.weak_months)
            row[f"train_{self.objective}"] = fold.train_score
            row["train_trades"] = fold.train_trades
            row["train_dsr"] = fold.train_dsr
            row["test_trades"] = fold.test.total_trades
            row["test_return"] = fold.test.total_return
            rows.append(row)
        return pd.DataFrame(rows)


def _months(months: frozenset[int]) -> str:
    return ",".join(str(month) for month in sorted(months)) or "-"


def fold_windows(index: pd.DatetimeIndex, config: WalkForwardConfig) -> list[Window]:
    first, last = index[0], index[-1]
    end_of_data = last + pd.Timedelta(days=1)
    train_offset = pd.DateOffset(years=config.train_years)
    test_offset = pd.DateOffset(years=config.test_years)

    windows = []
    test_start = first + train_offset
    while test_start <= last:
        test_end = min(test_start + test_offset, end_of_data)
        bars = int(((index >= test_start) & (index < test_end)).sum())
        if bars >= MIN_TEST_BARS:
            train_start = first if config.anchored else test_start - train_offset
            windows.append(Window(train_start, test_start, test_start, test_end))
        test_start = test_start + test_offset
    return windows


def _signal_key(config: StrategyConfig) -> StrategyConfig:
    defaults = StrategyConfig()
    return replace(config, **{name: getattr(defaults, name) for name in ENGINE_ONLY_FIELDS})


def _run_window(
    history: pd.DataFrame,
    config: StrategyConfig,
    pattern: SeasonalPattern,
    start: pd.Timestamp,
    end: pd.Timestamp,
    symbol: str,
    cache: dict[StrategyConfig, pd.DataFrame],
) -> BacktestResult:
    key = _signal_key(config)
    if key not in cache:
        cache[key] = compute_signals(history, config, pattern)
    signals = cache[key]
    window = signals[(signals.index >= start) & (signals.index < end)]
    return Backtester(config).run(window, symbol)


def _score(result: BacktestResult, objective: str) -> float:
    value = OBJECTIVES[objective](result)
    return value if pd.notna(value) else float("-inf")


def _select(
    evaluated: list[tuple[StrategyConfig, BacktestResult]], config: WalkForwardConfig
) -> tuple[StrategyConfig, BacktestResult]:
    eligible = [item for item in evaluated if item[1].total_trades >= config.min_trades]
    pool = eligible or evaluated
    return max(pool, key=lambda item: _score(item[1], config.objective))


def _chain(symbol: str, results: list[BacktestResult], close: pd.Series) -> BacktestResult:
    parts, level = [], 1.0
    for result in results:
        parts.append(result.equity * level)
        level *= float(result.equity.iloc[-1])
    equity = pd.concat(parts)
    trades = [result.trades for result in results if not result.trades.empty]
    bars = sum(result.exposure * len(result.equity) for result in results)
    return BacktestResult(
        symbol=symbol,
        trades=pd.concat(trades, ignore_index=True) if trades else empty_trades(),
        equity=equity,
        exposure=bars / len(equity),
        buy_hold_return=float(close.loc[equity.index[-1]] / close.loc[equity.index[0]] - 1),
    )


def walk_forward(
    data: pd.DataFrame,
    symbol: str,
    base_config: StrategyConfig | None = None,
    config: WalkForwardConfig | None = None,
) -> WalkForwardResult:
    base = base_config or StrategyConfig()
    wf = config or WalkForwardConfig()
    symbol = symbol.upper()
    frame = prepare_ohlcv(data)

    windows = fold_windows(frame.index, wf)
    if not windows:
        raise InsufficientDataError(
            f"walk-forward needs more than {wf.train_years} years of data plus a test window"
        )

    names = tuple(wf.grid)
    candidates = [
        replace(base, **dict(zip(names, values, strict=True)))
        for values in product(*(wf.grid[name] for name in names))
    ]

    folds = []
    for number, window in enumerate(windows, start=1):
        history = frame[frame.index < window.train_end]
        training = history[history.index >= window.train_start]
        pattern = estimate_seasonal_pattern(training["Close"], wf.seasonal_months)

        cache: dict[StrategyConfig, pd.DataFrame] = {}
        evaluated = [
            (
                candidate,
                _run_window(
                    history,
                    candidate,
                    pattern,
                    window.train_start,
                    window.train_end,
                    symbol,
                    cache,
                ),
            )
            for candidate in candidates
        ]
        chosen, train_result = _select(evaluated, wf)
        trial_sharpes = [per_period_sharpe(result.equity.pct_change()) for _, result in evaluated]
        train_dsr = deflated_sharpe_ratio(train_result.equity.pct_change(), trial_sharpes)

        test = _run_window(
            frame[frame.index < window.test_end],
            chosen,
            pattern,
            window.test_start,
            window.test_end,
            symbol,
            {},
        )
        folds.append(
            Fold(
                number=number,
                window=window,
                config=chosen,
                pattern=pattern,
                train_score=OBJECTIVES[wf.objective](train_result),
                train_trades=train_result.total_trades,
                test=test,
                train_dsr=train_dsr,
            )
        )

    oos_start = windows[0].test_start
    baseline_signals = compute_signals(frame, base, seasonal_pattern_for(symbol))
    baseline = Backtester(base).run(baseline_signals[baseline_signals.index >= oos_start], symbol)

    return WalkForwardResult(
        symbol=symbol,
        base_config=base,
        objective=wf.objective,
        parameters=names,
        folds=folds,
        out_of_sample=_chain(symbol, [fold.test for fold in folds], frame["Close"]),
        baseline=baseline,
        n_trials=len(candidates),
    )
