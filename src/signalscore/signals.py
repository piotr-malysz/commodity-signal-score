"""What is known at a month end about the month that follows. Every signal runs from -1 (short) to 1 (long)."""
import numpy as np
import pandas as pd

from .config import DISPLACED, KIJUN, LEAST_YEARS, OBV_MEAN, SENKOU, TENKAN, YEAR
from .prices import Bars, Panel


def spread(x: np.ndarray) -> np.ndarray:
    """Ranks across the markets of each row, from -1 for the lowest value to 1 for the highest."""
    rank, n = pd.DataFrame(x).rank(axis=1).to_numpy(), np.isfinite(x).sum(axis=1, keepdims=True)
    return (2 * rank - n - 1) / np.maximum(n - 1, 1)


def moved(p: Panel) -> np.ndarray:
    """Log return of the past year at the month ends."""
    x, a = p.path, p.ends[:-1]
    return np.where((a >= YEAR)[:, None], x[a] - x[a - YEAR], np.nan)


def cloud(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Ichimoku's lines from log prices, rounded so that equal levels are equal on every machine."""
    middle = {n: ((high.rolling(n).max() + low.rolling(n).min()) / 2).round(9) for n in (TENKAN, KIJUN, SENKOU)}
    ahead = ((middle[TENKAN] + middle[KIJUN]) / 2).shift(DISPLACED), middle[SENKOU].shift(DISPLACED)
    top, bottom = np.maximum(*ahead).round(9), np.minimum(*ahead).round(9)
    return {"tenkan": np.sign(middle[TENKAN] - middle[KIJUN]), "kijun": np.sign(close - middle[KIJUN]),
            "cloud": ((close > top).astype(float) - (close < bottom).astype(float)).where(bottom.notna()),
            "lag": np.sign(close - close.shift(DISPLACED))}


def ichimoku(p: Panel) -> np.ndarray:
    """Mean of the three chart conditions of the swing model: Tenkan against Kijun, the close against the cloud, and the
    close against the one 26 sessions ago. All of them are read from closes."""
    x = pd.DataFrame(p.path).round(9)
    lines = cloud(x, x, x)
    return ((lines["tenkan"] + lines["cloud"] + lines["lag"]) / 3).to_numpy()


def on_balance_volume(bars: Bars) -> np.ndarray:
    """On-balance volume against its mean of the ten sessions before."""
    close, volume = pd.DataFrame(bars.close).ffill(), pd.DataFrame(bars.volume).fillna(0.0)
    flow = (np.sign(close.diff()).fillna(0.0) * volume).cumsum()
    return np.sign(flow - flow.rolling(OBV_MEAN).mean().shift(1)).where(close.notna()).to_numpy()


def month_returns(p: Panel) -> pd.DataFrame:
    """Log return of every calendar month, empty with fewer than ten prices."""
    r = np.log1p(pd.DataFrame(p.r, p.days, p.markets))
    return r.groupby(p.days.to_period("M")).sum(min_count=10)


def season(history: pd.DataFrame, months: pd.PeriodIndex, years: int | None = None) -> np.ndarray:
    """How much more a market earned in this calendar month than in all months, on average over the years before the
    month that is traded: all of them, or the last ``years``."""
    rows = []
    for month in months:
        past = history[(history.index < month) & (True if years is None else history.index >= month - 12 * years)]
        same = past[past.index.month == month.month]
        rows.append((same.mean() - past.mean()).where(same.notna().sum() >= LEAST_YEARS))
    return np.array(rows)


def known(p: Panel, history: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """The signals at the month ends of the sample, months in rows; NaN where one is missing. ``history`` holds the
    month returns from which the seasons are learned, by default those of the panel."""
    a = p.ends[:-1]
    history = month_returns(p) if history is None else history
    ok = p.live[a] & (p.vol[a] > 0)
    out = {"trend": np.where(ok, np.sign(moved(p)), np.nan),
           "season": spread(np.where(ok, season(history[p.markets], p.months), np.nan))}
    if p.carry is not None:
        out["carry"] = spread(np.where(ok, p.carry[a], np.nan))
    out["chart"] = np.where(ok, ichimoku(p)[a], np.nan)
    if p.bars is not None:
        out["volume"] = np.where(ok, on_balance_volume(p.bars)[a], np.nan)
    return out
