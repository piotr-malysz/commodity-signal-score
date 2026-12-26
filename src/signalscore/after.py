"""Questions that were asked once the results were known: what one more vote is worth, decade by decade, the test years
taken together, where the money of the calendar came from, what the best rule of one sample was worth in another, and
what the tests say when days at the price limit are recognised without later prices.

They describe the results on all samples; no verdict uses them."""
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from . import books, guard, prices, signals, study
from .config import DATA, RECENT_YEARS, RESULTS, SAMPLES, SCORE, SCORE_ONCE, SIGNALS, TARGET
from .search import name
from .stats import level, resamples, sharpe
from .study import Case

ORDER = ("holdout", "research", "later")
PERIODS = ("1981-01", "1991-01", "2001-08", "2011-01", "2020-01", "2030-01")
BOOKS = {"trend": name("alone", ("trend",)), "season": name("alone", ("season",)), "carry": name("alone", ("carry",)),
         "chart": name("alone", ("chart",)), "score of three": name("score", SCORE), "score of four":
         name("score", SIGNALS), "all three agree": name("all agree", SCORE), "all four agree":
         name("all agree", SIGNALS)}


def after_votes(c: Case, names=SIGNALS) -> pd.DataFrame:
    """Every market in every month in which all signals took a side: the votes added up, and the return from the next
    close to the close after the month end, in basis points of a position held at 10% volatility a year."""
    p, sides = c.p, np.stack([np.sign(books.alone(c.signals, n, c.ok)) for n in names])
    vol = p.vol[p.ends[:-1]]
    earned = np.array([np.nansum(p.r[a + 2:b + 2], axis=0) for a, b in pairwise(p.ends)])
    month, market = np.nonzero((sides != 0).all(axis=0))
    return pd.DataFrame({"month": p.months[month], "votes": sides.sum(axis=0)[month, market].astype(int),
                         "bp": 1e4 * TARGET * earned[month, market] / vol[month, market]})


def by_votes(t: pd.DataFrame, months: pd.PeriodIndex) -> pd.DataFrame:
    """Average return by the number of votes, with 90% intervals from whole years drawn again."""
    picks, rows = resamples(len(months)), []
    for votes, g in t.groupby("votes"):
        sums = g.groupby("month")["bp"].agg(["sum", "size"]).reindex(months, fill_value=0).to_numpy()
        draws = sums[picks].sum(axis=1)
        lo, hi = np.nanquantile(draws[:, 0] / np.where(draws[:, 1] > 0, draws[:, 1], np.nan), [0.05, 0.95])
        rows.append({"votes": votes, "positions": len(g), "bp": g["bp"].mean(), "lo90": lo, "hi90": hi})
    return pd.DataFrame(rows)


def by_years(net: pd.DataFrame) -> pd.DataFrame:
    """Sharpe ratios after costs, decade by decade, and by how much adding up beat waiting (H3)."""
    _, _, mine, others = study.CLAIMS[2]
    rows = []
    for first, end in pairwise(PERIODS):
        now = net[(net.index >= first) & (net.index < end)]
        if len(now) < 24:
            continue
        r = study.compared(now, mine, others)
        rows.append({"years": f"{now.index[0].year}-{now.index[-1].year}", "months": len(now)}
                    | {label: sharpe(now[book]) for label, book in BOOKS.items()}
                    | {"add_minus_wait": r["estimate"], "lo90": r["lo90"], "hi90": r["hi90"]})
    return pd.DataFrame(rows)


def by_memory(c: Case) -> pd.DataFrame:
    """The season in markets whose calendar was learned from few years, and in those with many."""
    p, history = c.p, signals.month_returns(c.p)
    years = np.array([history[(history.index < m) & (history.index.month == m.month)].notna().sum() for m in p.months])
    rows = []
    for label, now in ((f"fewer than {RECENT_YEARS} years", years < RECENT_YEARS),
                       (f"{RECENT_YEARS} years or more", years >= RECENT_YEARS)):
        side = books.alone(c.signals, "season", c.ok & now)
        if side.any():
            rows.append({"calendar_from": label, "positions": int((side != 0).sum()),
                         **level(books.monthly(books.run(books.sized(side, p), p)))})
    return pd.DataFrame(rows)


def by_halves(nets: dict[str, pd.DataFrame], best: int = 2) -> pd.DataFrame:
    """How much of a result came from the two best half years of each book, and its Sharpe ratio without them."""
    rows = []
    for sample, net in nets.items():
        half = np.array([f"{m.year}, {'January to June' if m.month < 7 else 'July to December'}" for m in net.index])
        for label in ("trend", "season", "carry", "chart", "score of three"):
            x = net[BOOKS[label]]
            sums = x.groupby(half).sum().sort_values(ascending=False)
            top = sums.index[:best]
            rows.append({"sample": sample, "book": label, "total_pct": 100 * x.sum(), "best": "; ".join(top),
                         "best_pct": 100 * sums.iloc[:best].sum(), "sharpe": sharpe(x),
                         "sharpe_without": sharpe(x[~np.isin(half, top)])})
    return pd.DataFrame(rows)


def stretches(every: pd.DataFrame, months: int) -> pd.DataFrame:
    """Adding up against waiting (H3) in every stretch as long as the later sample."""
    _, _, mine, others = study.CLAIMS[2]
    ends = range(months, len(every) + 1)
    gap = [np.mean(sharpe(every[mine].iloc[k - months:k]) - sharpe(every[others].iloc[k - months:k])) for k in ends]
    return pd.DataFrame({"until": every.index[months - 1:], "add_minus_wait": gap})


def pooled(nets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The hypotheses that compare books, on both test samples together and on all years. The research sample shaped
    the tests, so the second line flatters them."""
    rows = []
    for years, samples in (("holdout and later", ("holdout", "later")), ("all years", ORDER)):
        net = pd.concat([nets[s] for s in samples])
        rows += [{"years": years, "months": len(net), "hypothesis": h, "what": what,
                  **study.compared(net, mine, others)} for h, what, mine, others in study.CLAIMS]
    return pd.DataFrame(rows)


def rules(nets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The Sharpe ratio of every rule in every sample, and the correlation of its ranks between the samples."""
    t = pd.DataFrame({s: sharpe(net.to_numpy()) for s, net in nets.items()}, index=nets["research"].columns)
    return t.sort_values("research", ascending=False).rename_axis("rule").reset_index(), \
        t.corr("spearman").rename_axis("sample").reset_index()


def limits(around: dict[str, Case], past: dict[str, Case]) -> pd.DataFrame:
    """The hypotheses that compare books, with price limits recognised from the half years around a day, as in the
    study, and from the half year before it alone. ``labels_changed``: closes that are locked in only one version."""
    rows = []
    for label, cases in (("half years around the day", around), ("half year before the day", past)):
        for sample, c in cases.items():
            days = slice(c.p.first, None)
            changed = int((np.isnan(c.p.r[days]) != np.isnan(around[sample].p.r[days])).sum())
            rows += [{"limits_seen_from": label, "sample": sample, "labels_changed": changed, "hypothesis": h,
                      "what": what, **study.compared(c.net, mine, others)} for h, what, mine, others in study.CLAIMS]
    return pd.DataFrame(rows)


def run(folder: Path = DATA) -> Path:
    for sample in SCORE_ONCE:
        guard.require_scored(sample)
    cases = {s: study.case(prices.by_contract(SAMPLES[s], folder)) for s in ORDER}
    past = {s: study.case(prices.by_contract(SAMPLES[s], folder, past_only=True)) for s in ORDER}
    nets, seen = {s: c.net for s, c in cases.items()}, {s: after_votes(c) for s, c in cases.items()}
    every = pd.concat(nets.values())
    votes = [by_votes(t, nets[s].index).assign(sample=s) for s, t in seen.items()]
    votes.append(by_votes(pd.concat(seen.values()), every.index).assign(sample="all years"))
    memory = pd.concat([by_memory(c).assign(sample=s) for s, c in cases.items()])
    each, ranks = rules(nets)
    return study._write({"by_votes": pd.concat(votes)[["sample", "votes", "positions", "bp", "lo90", "hi90"]],
                         "by_years": by_years(every), "pooled": pooled(nets), "rules": each, "rank_correlation": ranks,
                         "by_memory": memory[["sample", *memory.columns[:-1]]], "by_halves": by_halves(nets),
                         "stretches": stretches(every, len(nets["later"])), "price_limits": limits(cases, past)},
                        RESULTS / "after")
