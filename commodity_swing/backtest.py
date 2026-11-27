from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np
import pandas as pd

from .config import StrategyConfig
from .indicators import ICHIMOKU_WARMUP, TRADING_DAYS

ENGINE_COLUMNS = (
    "Open",
    "High",
    "Low",
    "Close",
    "atr",
    "size",
    "valid",
    "long_entry",
    "short_entry",
    "long_exit",
    "short_exit",
)
TRADE_COLUMNS = (
    "entry_date",
    "exit_date",
    "side",
    "entry_price",
    "exit_price",
    "size",
    "hold_days",
    "reason",
    "pnl",
)


class InsufficientDataError(ValueError):
    pass


class Side(IntEnum):
    LONG = 1
    SHORT = -1


class ExitReason(StrEnum):
    STOP = "STOP"
    TARGET = "TARGET"
    SIGNAL = "SIGNAL"
    TIME = "TIME"
    END = "END"


@dataclass(frozen=True)
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    side: Side
    entry_price: float
    exit_price: float
    size: float
    hold_days: int
    reason: ExitReason
    pnl: float

    def as_row(self) -> dict[str, object]:
        return {
            "entry_date": self.entry_date,
            "exit_date": self.exit_date,
            "side": self.side.name,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "size": self.size,
            "hold_days": self.hold_days,
            "reason": self.reason.value,
            "pnl": self.pnl,
        }


def empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=list(TRADE_COLUMNS))


def trade_stats(trades: pd.DataFrame) -> dict[str, float]:
    pnl = trades["pnl"].astype(float)
    if pnl.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_return": 0.0,
            "compounded_return": 0.0,
            "profit_factor": float("nan"),
            "avg_hold_days": float("nan"),
        }
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {
        "trades": len(pnl),
        "win_rate": float((pnl > 0).mean()),
        "avg_return": float(pnl.mean()),
        "compounded_return": float(np.prod(1 + pnl) - 1),
        "profit_factor": float(gains / losses) if losses > 0 else float("inf"),
        "avg_hold_days": float(trades["hold_days"].mean()),
    }


@dataclass(frozen=True)
class OpenPosition:
    side: Side
    entry_idx: int
    entry_price: float
    size: float
    stop: float
    target: float


@dataclass(frozen=True)
class BacktestResult:
    symbol: str
    trades: pd.DataFrame
    equity: pd.Series
    exposure: float
    buy_hold_return: float

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def total_return(self) -> float:
        return float(self.equity.iloc[-1] - 1)

    @property
    def annualized_return(self) -> float:
        years = len(self.equity) / TRADING_DAYS
        return float(self.equity.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan")

    @property
    def max_drawdown(self) -> float:
        return float((self.equity / self.equity.cummax() - 1).min())

    @property
    def sharpe(self) -> float:
        daily = self.equity.pct_change().dropna()
        std = daily.std()
        if not std > 0:
            return float("nan")
        return float(daily.mean() / std * np.sqrt(TRADING_DAYS))

    @property
    def win_rate(self) -> float:
        return trade_stats(self.trades)["win_rate"]

    @property
    def avg_return(self) -> float:
        return trade_stats(self.trades)["avg_return"]

    @property
    def profit_factor(self) -> float:
        return trade_stats(self.trades)["profit_factor"]

    def by_side(self) -> pd.DataFrame:
        rows = {
            side.name: trade_stats(self.trades[self.trades["side"] == side.name]) for side in Side
        }
        return pd.DataFrame.from_dict(rows, orient="index")

    def summary(self) -> dict[str, float | int]:
        return {
            "total_trades": self.total_trades,
            "win_rate": self.win_rate,
            "avg_return": self.avg_return,
            "total_return": self.total_return,
            "annualized_return": self.annualized_return,
            "buy_hold_return": self.buy_hold_return,
            "profit_factor": self.profit_factor,
            "max_drawdown": self.max_drawdown,
            "sharpe": self.sharpe,
            "exposure": self.exposure,
        }


def stop_or_target_hit(
    side: Side, open_: float, high: float, low: float, stop: float, target: float
) -> tuple[float, ExitReason] | None:
    if side is Side.LONG:
        if open_ <= stop:
            return open_, ExitReason.STOP
        if low <= stop:
            return stop, ExitReason.STOP
        if open_ >= target:
            return open_, ExitReason.TARGET
        if high >= target:
            return target, ExitReason.TARGET
        return None
    if open_ >= stop:
        return open_, ExitReason.STOP
    if high >= stop:
        return stop, ExitReason.STOP
    if open_ <= target:
        return open_, ExitReason.TARGET
    if low <= target:
        return target, ExitReason.TARGET
    return None


class Backtester:
    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()

    def _open(self, side: Side, idx: int, price: float, size: float, atr: float) -> OpenPosition:
        cfg = self.config
        return OpenPosition(
            side=side,
            entry_idx=idx,
            entry_price=price,
            size=size,
            stop=price - side * cfg.atr_stop_mult * atr,
            target=price + side * cfg.atr_target_mult * atr,
        )

    def _close(
        self,
        position: OpenPosition,
        idx: int,
        price: float,
        reason: ExitReason,
        dates: pd.DatetimeIndex,
    ) -> Trade:
        gross = position.side * (price / position.entry_price - 1)
        pnl = position.size * (gross - 2 * self.config.cost_per_side)
        return Trade(
            entry_date=dates[position.entry_idx],
            exit_date=dates[idx],
            side=position.side,
            entry_price=float(position.entry_price),
            exit_price=float(price),
            size=float(position.size),
            hold_days=idx - position.entry_idx + 1,
            reason=reason,
            pnl=float(pnl),
        )

    def run(self, signals: pd.DataFrame, symbol: str = "") -> BacktestResult:
        missing = [column for column in ENGINE_COLUMNS if column not in signals.columns]
        if missing:
            raise ValueError(f"signals frame is missing columns: {missing}")

        valid = np.flatnonzero(signals["valid"].to_numpy(dtype=bool))
        if valid.size == 0:
            raise InsufficientDataError(
                f"not enough data to compute indicators (about {ICHIMOKU_WARMUP} bars needed)"
            )

        cfg = self.config
        start = int(valid[0])
        dates = signals.index
        open_, high, low, close = (
            signals[column].to_numpy(dtype=float) for column in ("Open", "High", "Low", "Close")
        )
        atr = signals["atr"].to_numpy(dtype=float)
        size = signals["size"].to_numpy(dtype=float)
        long_entry = signals["long_entry"].to_numpy(dtype=bool)
        short_entry = signals["short_entry"].to_numpy(dtype=bool)
        long_exit = signals["long_exit"].to_numpy(dtype=bool)
        short_exit = signals["short_exit"].to_numpy(dtype=bool)

        n = len(signals)
        equity = 1.0
        curve = np.full(n, np.nan)
        trades: list[Trade] = []
        bars_in_market = 0
        position: OpenPosition | None = None
        pending_entry: tuple[Side, int] | None = None
        pending_exit: ExitReason | None = None

        for i in range(start, n):
            exited_today = False

            if pending_entry is not None and position is None:
                side, signal_idx = pending_entry
                position = self._open(side, i, open_[i], size[signal_idx], atr[signal_idx])
            elif pending_exit is not None and position is not None:
                trade = self._close(position, i, open_[i], pending_exit, dates)
                trades.append(trade)
                equity *= 1 + trade.pnl
                position = None
                exited_today = True
            pending_entry = pending_exit = None

            if position is not None:
                hit = stop_or_target_hit(
                    position.side, open_[i], high[i], low[i], position.stop, position.target
                )
                if hit is not None:
                    trade = self._close(position, i, hit[0], hit[1], dates)
                    trades.append(trade)
                    equity *= 1 + trade.pnl
                    position = None
                    exited_today = True

            if position is not None:
                bars_in_market += 1
                unrealized = position.side * (close[i] / position.entry_price - 1)
                curve[i] = equity * (1 + position.size * (unrealized - cfg.cost_per_side))
            else:
                curve[i] = equity

            if i == n - 1:
                break

            if position is None:
                if exited_today:
                    continue
                if long_entry[i]:
                    pending_entry = (Side.LONG, i)
                elif short_entry[i]:
                    pending_entry = (Side.SHORT, i)
            else:
                held = i - position.entry_idx + 1
                wants_exit = long_exit[i] if position.side is Side.LONG else short_exit[i]
                if held >= cfg.max_hold_days:
                    pending_exit = ExitReason.TIME
                elif held >= cfg.min_hold_days and wants_exit:
                    pending_exit = ExitReason.SIGNAL

        if position is not None:
            trade = self._close(position, n - 1, close[n - 1], ExitReason.END, dates)
            trades.append(trade)
            equity *= 1 + trade.pnl
            curve[n - 1] = equity

        equity_curve = pd.Series(curve, index=dates, name="equity").dropna()
        trade_frame = (
            pd.DataFrame([trade.as_row() for trade in trades], columns=list(TRADE_COLUMNS))
            if trades
            else empty_trades()
        )
        return BacktestResult(
            symbol=symbol,
            trades=trade_frame,
            equity=equity_curve,
            exposure=bars_in_market / len(equity_curve),
            buy_hold_return=float(close[-1] / close[start] - 1),
        )
