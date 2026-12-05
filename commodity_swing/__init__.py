from .backtest import (
    Backtester,
    BacktestResult,
    ExitReason,
    InsufficientDataError,
    Side,
    Trade,
)
from .benchmark import BenchmarkResult, random_entry_benchmark
from .config import StrategyConfig
from .data import DataError, download_ohlcv, load_csv, prepare_ohlcv
from .model import CommoditySwingModel
from .report import format_report, format_walk_forward_report
from .seasonality import (
    SEASONAL_PATTERNS,
    SeasonalPattern,
    estimate_seasonal_pattern,
    seasonal_pattern_for,
)
from .signals import compute_signals
from .spa import SPAResult, grid_returns, spa_test
from .walkforward import Fold, WalkForwardConfig, WalkForwardResult, walk_forward

__version__ = "0.2.0"

__all__ = [
    "SEASONAL_PATTERNS",
    "BacktestResult",
    "Backtester",
    "BenchmarkResult",
    "CommoditySwingModel",
    "DataError",
    "ExitReason",
    "Fold",
    "InsufficientDataError",
    "SPAResult",
    "SeasonalPattern",
    "Side",
    "StrategyConfig",
    "Trade",
    "WalkForwardConfig",
    "WalkForwardResult",
    "__version__",
    "compute_signals",
    "download_ohlcv",
    "estimate_seasonal_pattern",
    "format_report",
    "format_walk_forward_report",
    "grid_returns",
    "load_csv",
    "prepare_ohlcv",
    "random_entry_benchmark",
    "seasonal_pattern_for",
    "spa_test",
    "walk_forward",
]
