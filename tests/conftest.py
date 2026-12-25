import urllib.request
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from signalscore import data, prices, study
from signalscore.config import BY_CONTRACT, SIGNALS, Sample

START, FIRST = "1986-01-01", "2000-01-01"


def restless(sessions: int, markets: int, rng: np.random.Generator) -> np.ndarray:
    """Daily returns without memory, with volatility that comes in clusters."""
    log_vol, out = np.zeros(markets), np.empty((sessions, markets))
    for t in range(sessions):
        log_vol = 0.98 * log_vol + 0.08 * rng.standard_normal(markets)
        out[t] = 0.012 * np.exp(log_vol) * rng.standard_normal(markets)
    return out


def market_panel(r: np.ndarray, first: str = FIRST, start: str = START, carry=None, rolled=None,
                 bars=None) -> prices.Panel:
    days = pd.bdate_range(start, periods=len(r))
    names = BY_CONTRACT[:r.shape[1]]
    changed = pd.DataFrame(np.zeros(r.shape, bool) if rolled is None else rolled, days, names)
    slope = None if carry is None else pd.DataFrame(carry, days, names)
    p = prices.panel(pd.DataFrame(r, days, names), changed, Sample(first, days[-1].date().isoformat()), slope, bars)
    return replace(p, r=p.r.copy(), rolled=p.rolled.copy())         # so that a test may write its own days into it


def flat_bars(p: prices.Panel) -> prices.Bars:
    """Bars that open at the close of the day before and stay between the two closes."""
    close = np.exp(p.path)
    before = np.vstack([close[:1], close[:-1]])
    return prices.Bars(before.copy(), np.maximum(before, close), np.minimum(before, close), close,
                       np.full(close.shape, 1000.0))


@pytest.fixture(scope="session")
def walk():
    """Twelve markets without memory: fourteen years of history and thirteen of the sample."""
    rng = np.random.default_rng(5)
    r = restless(7000, 12, rng)
    p = market_panel(r, carry=np.cumsum(0.002 * rng.standard_normal(r.shape), axis=0))
    return replace(p, bars=flat_bars(p))


@pytest.fixture(scope="session")
def seasonal():
    """The same markets, each with a calendar of its own that never changes."""
    rng = np.random.default_rng(6)
    r = restless(7000, 12, np.random.default_rng(5))
    month = pd.bdate_range(START, periods=len(r)).month.to_numpy() - 1
    return market_panel(r + rng.normal(0, 0.0015, (12, 12))[month],
                        carry=np.cumsum(0.002 * rng.standard_normal(r.shape), axis=0))


@pytest.fixture(scope="session")
def planted():
    """Twenty-seven markets with four independent signals, each of which moves the month that follows it by the same
    small amount: 4 basis points of the price a day, against a volatility of 1.2%."""
    rng = np.random.default_rng(8)
    p = market_panel(0.012 * rng.standard_normal((7000, 27)))
    s = {n: rng.choice([-1.0, 1.0], (len(p.months), 27)) for n in SIGNALS}
    drift = 0.0004 * sum(s.values())
    for i, (a, b) in enumerate(pairwise(p.ends)):
        p.r[a + 2:b + 2] += drift[i]
    return study.case(p, known=s)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test asked for a download")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(data, "yahoo_file", refuse)
