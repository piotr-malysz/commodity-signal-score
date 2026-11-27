from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

SCORE_CONDITIONS = 7

Direction = Literal["both", "long", "short"]
DIRECTIONS: tuple[str, ...] = get_args(Direction)


@dataclass(frozen=True)
class StrategyConfig:
    direction: Direction = "both"
    min_hold_days: int = 5
    max_hold_days: int = 30
    rsi_period: int = 14
    cci_period: int = 20
    atr_period: int = 14
    vol_period: int = 20
    obv_ma_period: int = 10
    rsi_oversold: float = 35.0
    rsi_overbought: float = 65.0
    cci_oversold: float = -100.0
    cci_overbought: float = 100.0
    min_score: int = 5
    atr_stop_mult: float = 2.0
    atr_target_mult: float = 3.0
    target_vol: float = 0.20
    min_size: float = 0.5
    max_size: float = 2.0
    cost_per_side: float = 0.0005

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {list(DIRECTIONS)}, got {self.direction!r}")
        periods = {
            "rsi_period": self.rsi_period,
            "cci_period": self.cci_period,
            "atr_period": self.atr_period,
            "vol_period": self.vol_period,
            "obv_ma_period": self.obv_ma_period,
        }
        for name, value in periods.items():
            if value < 2:
                raise ValueError(f"{name} must be at least 2, got {value}")
        if self.min_hold_days < 1:
            raise ValueError("min_hold_days must be at least 1")
        if self.min_hold_days > self.max_hold_days:
            raise ValueError("min_hold_days must not exceed max_hold_days")
        if not 1 <= self.min_score <= SCORE_CONDITIONS:
            raise ValueError(f"min_score must be between 1 and {SCORE_CONDITIONS}")
        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if self.cci_oversold >= self.cci_overbought:
            raise ValueError("cci_oversold must be below cci_overbought")
        if self.atr_stop_mult <= 0 or self.atr_target_mult <= 0:
            raise ValueError("ATR multipliers must be positive")
        if self.target_vol <= 0:
            raise ValueError("target_vol must be positive")
        if not 0 < self.min_size <= self.max_size:
            raise ValueError("position size bounds must satisfy 0 < min_size <= max_size")
        if not 0 <= self.cost_per_side < 0.1:
            raise ValueError("cost_per_side must be in [0, 0.1)")
