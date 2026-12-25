"""When Yahoo's front contracts stopped trading: the session after it, the series jumps to the next contract."""
import functools

import pandas as pd
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar

from .config import MARKETS


class _Exchange(USFederalHolidayCalendar):
    """Days without a settlement: federal holidays but Columbus, Veterans and Juneteenth days, plus Good Friday."""
    rules = [r for r in USFederalHolidayCalendar.rules
             if not any(word in r.name for word in ("Columbus", "Veterans", "Juneteenth"))] + [GoodFriday]


SESSION = pd.offsets.CustomBusinessDay(calendar=_Exchange())
_MONTH = {letter: k for k, letter in enumerate("FGHJKMNQUVXZ", start=1)}


@functools.cache
def _sessions(year: int, month: int) -> pd.DatetimeIndex:
    first = pd.Timestamp(year, month, 1)
    return pd.date_range(first, first + pd.offsets.MonthEnd(0), freq=SESSION)


def last_trading_day(market: str, year: int, month: int) -> pd.Timestamp:
    """Last trading day of the contract for delivery in that month, from the rules of the exchange."""
    before = (year - 1, 12) if month == 1 else (year, month - 1)
    this = _sessions(year, month)
    if market == "CL":                                  # three sessions before the 25th of the month before
        day = pd.Timestamp(*before, 25)
        return (day if day in _sessions(*before) else day - SESSION) - 3 * SESSION
    if market in ("HO", "RB", "SB"):
        return _sessions(*before)[-1]
    if market == "NG":
        return pd.Timestamp(year, month, 1) - 3 * SESSION
    if market in ("ZC", "ZW", "KE", "ZS", "ZM", "ZL"):
        return pd.Timestamp(year, month, 15) - SESSION
    if market == "GF":                                  # the last Thursday
        return this[this.dayofweek == 3][-1]
    place = {"GC": -3, "SI": -3, "HG": -3, "PL": -3, "PA": -3, "KC": -9, "CT": -17, "LE": -1, "HE": 9}
    return this[place[market]]


def last_trading_days(market: str, first_year: int, last_year: int) -> list[pd.Timestamp]:
    return [last_trading_day(market, year, _MONTH[letter])
            for year in range(first_year, last_year + 1) for letter in MARKETS[market].months]
