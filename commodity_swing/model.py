from __future__ import annotations

import pandas as pd

from .backtest import Backtester, BacktestResult
from .config import StrategyConfig
from .data import prepare_ohlcv
from .seasonality import SeasonalPattern, seasonal_pattern_for
from .signals import compute_signals


class CommoditySwingModel:
    def __init__(
        self,
        data: pd.DataFrame,
        symbol: str,
        config: StrategyConfig | None = None,
        pattern: SeasonalPattern | None = None,
    ) -> None:
        self.symbol = symbol.upper()
        self.config = config or StrategyConfig()
        self.pattern = pattern or seasonal_pattern_for(self.symbol)
        self.data = prepare_ohlcv(data)
        self.signals = compute_signals(self.data, self.config, self.pattern)

    def backtest(self) -> BacktestResult:
        return Backtester(self.config).run(self.signals, self.symbol)
