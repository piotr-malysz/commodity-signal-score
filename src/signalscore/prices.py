"""One close a day for every market, returns across the rolls, volatility, carry, and the month ends at which the books
are renewed."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, dates
from .config import (
    AFTERNOON,
    AT_YAHOO,
    BY_CONTRACT,
    DATA,
    HALF_YEAR,
    HALFLIFE,
    HISTORY,
    MARKETS,
    MONTH,
    REPEATED,
    SEEN,
    UNCHANGED,
    YAHOO_FROM,
    YEAR,
    Sample,
)


@dataclass
class Bars:
    """Yahoo's front contracts without the jumps of the rolls: each day in proportion to its close."""
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray


@dataclass
class Panel:
    """Sessions in rows, markets in columns."""
    days: pd.DatetimeIndex
    markets: list[str]
    r: np.ndarray               # return from one free close to the next, NaN on a day without one
    vol: np.ndarray             # volatility a year, exponentially weighted
    live: np.ndarray            # enough prices, and few of them unchanged
    rolled: np.ndarray          # days on which the held contract was exchanged for the next one
    carry: np.ndarray | None    # a year; above zero when the nearer contract is dearer
    first: int                  # first session of the sample
    ends: np.ndarray            # month ends: the books are renewed at all but the last one
    bars: Bars | None = None

    @property
    def path(self) -> np.ndarray:
        """Cumulative log return; flat on days without a price, NaN before the first one."""
        known = np.logical_or.accumulate(np.isfinite(self.r), axis=0)
        return np.where(known, np.cumsum(np.log1p(np.nan_to_num(self.r)), axis=0), np.nan)

    @property
    def sector(self) -> np.ndarray:
        return np.array([MARKETS[m].sector for m in self.markets])

    @property
    def months(self) -> pd.PeriodIndex:
        """The months for which the books are held."""
        return self.days[self.ends[:-1]].to_period("M") + 1

    def only(self, keep: np.ndarray) -> "Panel":
        """The markets for which ``keep`` is true."""
        k = np.flatnonzero(keep)
        cut = {name: getattr(self, name)[:, k] for name in ("r", "vol", "live", "rolled")}
        return replace(self, markets=[self.markets[i] for i in k], **cut,
                       carry=None if self.carry is None else self.carry[:, k],
                       bars=None if self.bars is None else Bars(*(x[:, k] for x in vars(self.bars).values())))


def daily(d: pd.DataFrame) -> pd.DataFrame:
    """One row a day. Up to about 2009 a day has a single row, stamped 23:00, its settlement. Later there are hourly
    rows as well, and the row of 23:00 can hold the close of the day before: such a day takes its last afternoon
    price."""
    d = d.dropna(subset=["PRICE"])
    d = d.assign(day=d["DATETIME"].dt.normalize())
    d = d[d["day"].dt.dayofweek < 5]
    hour = d["DATETIME"].dt.hour
    out = d.groupby("day").last()
    afternoon = d[(hour >= AFTERNOON) & (hour < 23)].groupby("day").last()
    out.loc[afternoon.index] = afternoon
    return out


def across_rolls(d: pd.DataFrame) -> pd.Series:
    """Return of the contract that is held; on a roll, that of the new contract from its own price the day before."""
    price, held, before = d["PRICE"], d["PRICE_CONTRACT"], d.shift(1)
    same = held == before["PRICE_CONTRACT"]
    rolled = ~same & (held == before["FORWARD_CONTRACT"])
    base = before["PRICE"].where(same).fillna(before["FORWARD"].where(rolled))
    return (price / base - 1).where((price > 0) & (base > 0))


def limit_days(price: pd.Series, held: pd.Series, past_only: bool = False) -> pd.Series:
    """Days that closed at the daily limit of the exchange: the largest move of the half years around it, repeated to
    the tick. This looks at later days, but only to recognise a rule that everyone knew at the time. With ``past_only``
    the half year before the day has to do, so no label depends on a later price."""
    move = price.diff().abs().where(held == held.shift(1)).round(6).to_numpy()
    ahead = 0 if past_only else HALF_YEAR
    top = pd.Series(move).rolling(HALF_YEAR + ahead + 1, center=not past_only, min_periods=60).max().to_numpy()
    out = np.zeros(len(move), bool)
    for i in np.flatnonzero((move > 0) & (move >= 0.999 * top)):
        near = move[max(0, i - HALF_YEAR):i + ahead + 1]
        out[i] = (np.abs(near - move[i]) <= 1e-4 * move[i]).sum() >= REPEATED
    return pd.Series(out, price.index)


def skip_limits(r: pd.Series, locked: pd.Series) -> pd.Series:
    """Nobody can trade at a price that is locked at the limit: its return is added to the next free close."""
    growth = (1 + r.fillna(0)).cumprod()
    free = growth[r.notna() & ~locked]
    return (free / free.shift(1).fillna(1) - 1).reindex(r.index)


def carry(d: pd.DataFrame) -> pd.Series:
    """Slope between the held contract and its neighbour, a year, averaged over a month. On days without a price of the
    contract that is meant for it, the next contract is used."""
    def slope(other: str) -> pd.Series:
        held, neighbour = (((d[f"{c}_CONTRACT"] // 10000) * 12 + (d[f"{c}_CONTRACT"] // 100) % 100)
                           for c in ("PRICE", other))
        months = neighbour - held
        return (-(d[other] / d["PRICE"] - 1) / months * 12).where(months != 0)

    return slope("CARRY").fillna(slope("FORWARD")).rolling(MONTH, min_periods=5).mean()


def panel(r: pd.DataFrame, rolled: pd.DataFrame, sample: Sample, slope: pd.DataFrame | None = None,
          bars: Bars | None = None) -> Panel:
    seen = r.notna().rolling(61).sum() >= SEEN
    moving = (r == 0).rolling(61).mean() <= UNCHANGED
    vol = np.sqrt((r**2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean() * YEAR).ffill(limit=5)
    days = r.index
    last = pd.Series(np.arange(len(days)), days).groupby(days.to_period("M")).last().to_numpy()
    start = int(days.searchsorted(pd.Timestamp(sample.start)))
    if start - 1 not in last:
        raise ValueError("A sample starts with the first session of a month, after some history")
    return Panel(days=days, markets=list(r), r=r.to_numpy(), vol=vol.to_numpy(), live=(seen & moving).to_numpy(),
                 rolled=rolled.reindex(days).eq(True).to_numpy(),
                 carry=None if slope is None else slope.reindex(days).ffill(limit=10).to_numpy(), first=start,
                 ends=last[last >= start - 1], bars=bars)


def by_contract(sample: Sample, folder: Path = DATA, past_only: bool = False) -> Panel:
    """The main source: from the first price to the end of the sample. ``past_only``: see ``limit_days``."""
    r, rolled, slope = {}, {}, {}
    for m in BY_CONTRACT:
        d = daily(data.contracts(m, HISTORY, sample.end, folder))
        r[m] = skip_limits(across_rolls(d), limit_days(d["PRICE"], d["PRICE_CONTRACT"], past_only))
        rolled[m] = (d["PRICE_CONTRACT"] != d["PRICE_CONTRACT"].shift(1)) & r[m].notna()
        slope[m] = carry(d)
    return panel(pd.DataFrame(r), pd.DataFrame(rolled), sample, pd.DataFrame(slope))


def at_yahoo(sample: Sample, folder: Path = DATA) -> Panel:
    """The second source: front contracts, without the return of the session on which the series jumps to the next
    one."""
    r, rolled, raw = {}, {}, {}
    for m in AT_YAHOO:
        d = data.front(m, YAHOO_FROM, sample.end, folder)
        d = d[(d["Close"] > 0) & (d.index.dayofweek < 5)]
        ends = pd.DatetimeIndex(dates.last_trading_days(m, d.index[0].year, d.index[-1].year + 1))
        held = pd.Series(ends.searchsorted(d.index, side="left"), d.index)
        same = held == held.shift(1)
        r[m] = skip_limits((d["Close"] / d["Close"].shift(1) - 1).where(same), limit_days(d["Close"], held))
        rolled[m] = ~same
        level = (1 + (d["Close"] / d["Close"].shift(1) - 1).where(same).fillna(0)).cumprod()
        x = d[["Open", "High", "Low", "Close"]].mul(level / d["Close"], axis=0)
        x["High"], x["Low"] = x.max(axis=1), x.min(axis=1)          # a few closes lie outside the range of their day
        raw[m] = x.assign(Volume=d["Volume"])
    r = pd.DataFrame(r)
    bars = Bars(*(pd.DataFrame({m: x[c] for m, x in raw.items()}).reindex(r.index).to_numpy() for c in data.BARS))
    return panel(r, pd.DataFrame(rolled), sample, bars=bars)
