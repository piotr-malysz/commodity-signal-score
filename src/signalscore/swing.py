"""The swing model from which the study began: five conditions on daily bars, each market traded alone, with an ATR stop
and target. Signals are read at the close and filled at the next open."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from . import books, signals, theory
from .config import (
    ATR,
    HOLD,
    LEAST_YEARS,
    ROUND_TRIP_BP,
    SEASON_MONTHS,
    STOP_ATRS,
    SWING_DAYS,
    SWING_SIZE,
    SWING_VOL,
    TARGET_ATRS,
    YEAR,
)
from .prices import Bars, Panel


@dataclass(frozen=True)
class Rule:
    least: int = 5              # conditions that have to agree
    stop: float = 2.0           # ATRs
    target: float = 3.0


CONDITIONS = ("season", "volume", "tenkan", "cloud", "lag")
LEARN_YEARS = 4                 # before the first rule is picked
GRID = [Rule(*x) for x in product((3, 4, 5), STOP_ATRS, TARGET_ATRS)]


def true_range(b: Bars) -> np.ndarray:
    before = np.vstack([np.full(b.close.shape[1], np.nan), pd.DataFrame(b.close).ffill().to_numpy()[:-1]])
    return np.fmax(b.high - b.low, np.fmax(np.abs(b.high - before), np.abs(b.low - before)))


def atr(b: Bars) -> np.ndarray:
    """Average true range with Wilder's smoothing."""
    return pd.DataFrame(true_range(b)).ewm(alpha=1 / ATR, min_periods=ATR).mean().to_numpy()


def seasons(p: Panel, history: pd.DataFrame) -> np.ndarray:
    """1 in the four best months of the calendar if they gained, -1 in the four worst if they lost, by all years before
    the current one."""
    out, years, months = np.zeros(p.r.shape), p.days.year.to_numpy(), p.days.month.to_numpy()
    for year in np.unique(years):
        past = history.loc[history.index.year < year, p.markets]
        mean = past.groupby(past.index.month).mean().where(past.groupby(past.index.month).count() >= LEAST_YEARS)
        if len(mean) < 12:
            continue
        rank = mean.rank()
        kind = ((rank > 12 - SEASON_MONTHS) & (mean > 0)).astype(float) - ((rank <= SEASON_MONTHS) & (mean < 0))
        now = years == year
        out[now] = kind.reindex(months[now]).to_numpy()
    return out


def conditions(p: Panel, history: pd.DataFrame) -> dict[str, np.ndarray]:
    """The five conditions and the side of the Kijun, which only closes positions: each -1, 0 or 1 on every day."""
    high, low, close = (pd.DataFrame(np.log(np.where(x > 0, x, np.nan))).round(9)          # crude oil fell below zero
                        for x in (p.bars.high, p.bars.low, p.bars.close))
    lines = signals.cloud(high, low, close)
    out = {"season": seasons(p, history), "volume": signals.on_balance_volume(p.bars)} | lines
    return {name: np.nan_to_num(np.asarray(x)) for name, x in out.items()}


def trades(b: Bars, j: int, c: dict[str, np.ndarray], unit: np.ndarray, size: np.ndarray, rolled: np.ndarray,
           rule: Rule, cost: float) -> np.ndarray:
    """Daily result of one market. The stop comes first if a bar touches both levels, a gap is filled at the open."""
    open_, high, low, close = (x[:, j] for x in (b.open, b.high, b.low, b.close))
    votes = np.stack([c[n][:, j] for n in CONDITIONS])
    out_of = {1: (c["kijun"][:, j] < 0) | (c["cloud"][:, j] < 0) | (c["season"][:, j] < 0),
              -1: (c["kijun"][:, j] > 0) | (c["cloud"][:, j] > 0) | (c["season"][:, j] > 0)}
    known = np.isfinite(unit) & np.isfinite(size) & np.isfinite(close)
    entry = np.zeros(len(close), int)
    for side in (1, -1):
        entry[((votes == side).sum(axis=0) >= rule.least) & ~out_of[side] & known] = side
    result, side, start, leave = np.zeros(len(close)), 0, 0, False
    price = held = stop = target = last = 0.0
    for t in range(1, len(close)):
        if not np.isfinite(close[t]):
            continue
        closed = False
        if side and rolled[t]:
            result[t] -= 2 * held * cost
        if side and leave:
            result[t] += held * (side * (open_[t] - last) / price - cost)
            side, leave, closed = 0, False, True
        elif not side and entry[t - 1] and np.isfinite(open_[t]):
            side, start, price, held = entry[t - 1], t, open_[t], size[t - 1]
            stop, target, last = price - side * rule.stop * unit[t - 1], price + side * rule.target * unit[t - 1], price
            result[t] -= held * cost
        if side:
            fill = _filled(side, open_[t], high[t], low[t], stop, target)
            if fill is not None:
                result[t] += held * (side * (fill - last) / price - cost)
                side, closed = 0, True
            else:
                result[t] += held * side * (close[t] - last) / price
                last, days = close[t], t - start + 1
                leave = days >= HOLD[1] or (days >= HOLD[0] and out_of[side][t])
        if closed:
            entry[t] = 0
    return result


def _filled(side: int, open_: float, high: float, low: float, stop: float, target: float) -> float | None:
    if side * (open_ - stop) <= 0 or side * (open_ - target) >= 0:
        return open_
    if (low <= stop) if side > 0 else (high >= stop):
        return stop
    if (high >= target) if side > 0 else (low <= target):
        return target
    return None


def grid(p: Panel, history: pd.DataFrame, rules=GRID) -> dict[Rule, pd.Series]:
    """Daily result of every rule: the capital is split equally among the markets, each position is sized to 20%
    volatility a year."""
    c, unit = conditions(p, history), atr(p.bars)
    r = pd.DataFrame(np.log(p.bars.close)).ffill().diff()
    size = (SWING_VOL / (r.rolling(SWING_DAYS).std() * np.sqrt(YEAR))).clip(*SWING_SIZE).to_numpy()
    cost = [1e-4 * ROUND_TRIP_BP[s] / 2 for s in p.sector]
    return {rule: pd.Series(np.mean([trades(p.bars, j, c, unit[:, j], size[:, j], p.rolled[:, j], rule, cost[j])
                                     for j in range(len(p.markets))], axis=0), p.days) for rule in rules}


def by_votes(p: Panel, history: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The same five conditions without stops, positions renewed every day at the next close: traded where at least so
    many agree, or in proportion to the sum of the votes. Before and after costs, at equal risk in every market."""
    c = conditions(p, history)
    votes = np.stack([c[n] for n in CONDITIONS])
    ok = p.live & (p.vol > 0)
    sides = {f"at least {k} of 5": ((votes > 0).sum(axis=0) >= k).astype(float) - ((votes < 0).sum(axis=0) >= k)
             for k in (5, 4, 3)} | {"votes added up": votes.sum(axis=0) / np.sqrt(5)}
    out = {}
    for name, side in sides.items():
        w = np.where(ok, side / np.where(ok, p.vol, 1.0), 0.0) / np.maximum(ok.sum(axis=1, keepdims=True), 1)
        held = np.vstack([np.zeros((2, w.shape[1])), w[:-2]])
        out[name] = pd.DataFrame({"gross": (held * np.nan_to_num(p.r)).sum(axis=1)} | books.costs(held, p), p.days)
    return out


def formula() -> dict[str, float]:
    """The share of the Sharpe ratio of the votes that each of these rules would keep if the conditions were
    independent."""
    return {f"at least {k} of 5": theory.share_kept(5, k) for k in (5, 4, 3)}


def stopped(w: np.ndarray, p: Panel, stop: float, late: bool = False, slippage: float = 0.0) -> pd.DataFrame:
    """The result of ``books.run`` with a stop on every position, ``stop`` ATRs from the close at which it was opened.
    The stop is filled at its price, less ``slippage`` ATRs, after a gap at the open; or, if ``late``, at the close of
    the next session. The market is entered again at the next month end."""
    b, unit = p.bars, atr(p.bars)
    close = pd.DataFrame(b.close).ffill().to_numpy()
    held, result = np.zeros(p.r.shape), np.zeros(p.r.shape)
    for i, (a, z) in enumerate(zip(p.ends[:-1], p.ends[1:], strict=True)):
        for j in np.flatnonzero(w[i]):
            days = np.arange(a + 2, min(z + 2, len(close)))
            held[days, j], result[days, j] = w[i, j], w[i, j] * np.nan_to_num(p.r[days, j])
            side, entry = np.sign(w[i, j]), close[a + 1, j]
            if not np.isfinite(unit[a + 1, j]) or not np.isfinite(entry):
                continue
            level = entry - side * stop * unit[a + 1, j]
            hit = days[(b.low[days, j] <= level) if side > 0 else (b.high[days, j] >= level)]
            if not len(hit):
                continue
            t = hit[0]
            if not late:
                fill = min(b.open[t, j], level) if side > 0 else max(b.open[t, j], level)
                fill -= side * slippage * unit[a + 1, j]
                result[t, j] = w[i, j] * (fill / close[t - 1, j] - 1)
            out = days[days > t + late]
            held[out, j] = result[out, j] = 0.0
    return pd.DataFrame({"gross": result.sum(axis=1)} | books.costs(held, p), p.days).iloc[p.first:]
