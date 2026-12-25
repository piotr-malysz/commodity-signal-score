from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import market_panel

from signalscore import now, prices, signals
from signalscore.config import Sample


@pytest.fixture
def last(walk):
    return replace(walk, ends=np.array([len(walk.days) - 1] * 2))


def test_the_table_shows_what_every_signal_says_today(last):
    t = now.table(last, signals.month_returns(last))
    assert len(t) == len(last.markets)
    assert t["added up, %"].abs().is_monotonic_decreasing
    assert ((t["all agree, %"] != 0) == (t["votes"].abs() == 3)).all()
    assert (np.sign(t["all agree, %"]) == np.sign(t["votes"].where(t["votes"].abs() == 3, 0))).all()
    year = np.log1p(last.r[-252:]).sum(axis=0)
    crude = t[t["market"] == "WTI crude oil"].iloc[0]
    assert crude["trend"] == np.sign(year[0])


def test_the_season_is_that_of_the_month_to_come(monkeypatch):
    r = 0.01 * np.random.default_rng(0).standard_normal((4000, 12))
    monkeypatch.setattr(prices, "at_yahoo", lambda sample, folder: market_panel(r))
    p = now.today(Sample("2000-01-01", "2001-05-01"))
    assert str(p.months[-1]) == str(p.days[-1].to_period("M") + 1)
    assert len(p.months) == 1
    history = signals.month_returns(p)
    assert history.index[-1] == p.days[-1].to_period("M")
    jump = history.copy()
    jump.loc[jump.index.month == p.months[-1].month, p.markets[2]] += 1.0
    t = now.table(p, jump).set_index("market")
    assert t["season"].idxmax() == "heating oil"
    assert isinstance(t, pd.DataFrame)
