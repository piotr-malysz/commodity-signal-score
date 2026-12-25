import pandas as pd
import pytest

from signalscore.config import AT_YAHOO, MARKETS
from signalscore.dates import last_trading_day, last_trading_days


@pytest.mark.parametrize(("market", "year", "month", "day"), [
    ("CL", 2020, 5, "2020-04-21"),      # the day after the price went below zero
    ("NG", 2021, 1, "2020-12-29"),
    ("HO", 2020, 1, "2019-12-31"),
    ("GC", 2019, 12, "2019-12-27"),
    ("ZC", 2019, 12, "2019-12-13"),
    ("KC", 2019, 12, "2019-12-18"),
    ("CT", 2019, 12, "2019-12-06"),
    ("LE", 2019, 12, "2019-12-31"),
    ("HE", 2019, 12, "2019-12-13"),
    ("SB", 2020, 3, "2020-02-28"),
])
def test_last_trading_days_follow_the_rules_of_the_exchanges(market, year, month, day):
    assert last_trading_day(market, year, month) == pd.Timestamp(day)


@pytest.mark.parametrize("market", AT_YAHOO)
def test_every_market_has_its_contracts_in_order(market):
    days = last_trading_days(market, 2001, 2026)
    assert len(days) == 26 * len(MARKETS[market].months)
    assert days == sorted(set(days))
