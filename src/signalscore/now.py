"""The signals of every market today, and the positions of a book that adds them up next to one that waits until they
agree."""
import numpy as np
import pandas as pd

from . import books, prices, signals
from .config import DATA, HISTORY, MARKETS, TARGET, YAHOO_FROM, Sample
from .search import name, rules

NAMES = ("trend", "season", "chart")            # the front contracts of Yahoo do not show the carry


def table(p: prices.Panel, history: pd.DataFrame) -> pd.DataFrame:
    """One row a market, the largest position first. The panel ends today, and the season is that of the month to
    come."""
    s = signals.known(p, history)
    ok = books.complete(s, NAMES)
    w = rules(s, ok, p, NAMES)
    now = {n: s[n][-1] for n in NAMES}
    out = pd.DataFrame({"market": [MARKETS[m].name for m in p.markets], **now,
                        "votes": sum(np.sign(np.nan_to_num(x)) for x in now.values()).astype(int),
                        "added up, %": 100 * w[name("score", NAMES)][-1],
                        "all agree, %": 100 * w[name("all agree", NAMES)][-1]})
    return out[ok[-1]].sort_values("added up, %", key=np.abs, ascending=False)


def today(sample: Sample, folder=DATA) -> prices.Panel:
    """Yahoo's front contracts with the last session as the day on which the books are renewed."""
    p = prices.at_yahoo(sample, folder)
    p.ends = np.array([len(p.days) - 1] * 2)
    return p


def report(folder=DATA) -> str:
    day = pd.Timestamp.today().normalize()
    p = today(Sample(day.replace(day=1).date().isoformat(), day.date().isoformat()), folder)
    past = signals.month_returns(prices.by_contract(Sample("2024-03-01", "2024-03-28"), folder))
    mine = signals.month_returns(p)
    rows = table(p, past.combine_first(mine[mine.index < p.months[-1]]))
    return (f"Closes of {p.days[-1].date()}, season of {p.months[-1].strftime('%B')}, learned since "
            f"{HISTORY[:4]} ({YAHOO_FROM[:4]} for coffee).\nSignals from -1 to 1, positions in % of the capital at "
            f"{TARGET:.0%} volatility a year.\n\n{rows.to_string(index=False, float_format=lambda x: f'{x:.1f}')}")
