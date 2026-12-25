"""Every rule that can be made of the signals, and what the best of them is worth once the search is counted."""
from itertools import combinations

import numpy as np
import pandas as pd

from . import books
from .config import SIGNALS, WARM_UP
from .prices import Panel
from .stats import resamples, sharpe


def name(kind: str, names) -> str:
    return f"{kind}: {' + '.join(names)}"


def rules(signals: dict[str, np.ndarray], ok: np.ndarray, p: Panel, names=SIGNALS) -> dict[str, np.ndarray]:
    """Positions of every rule: each signal alone, and for every combination the score, the votes, and the books that
    wait until all, or all but one, agree."""
    strength = {n: books.sized(books.alone(signals, n, ok), p) for n in names}
    votes = {n: books.sized(np.sign(books.alone(signals, n, ok)), p) for n in names}
    out = {name("alone", (n,)): w for n, w in strength.items()}
    for k in range(2, len(names) + 1):
        for c in combinations(names, k):
            out[name("score", c)] = books.rescaled(sum(strength[n] for n in c), p)
            out[name("votes", c)] = books.rescaled(sum(votes[n] for n in c), p)
            out[name("all agree", c)] = books.sized(books.agree(signals, c, ok), p)
            if k > 2:
                out[name("all but one", c)] = books.sized(books.agree(signals, c, ok, k - 1), p)
    if {"trend", "season"} <= set(names):
        out["trend, vetoed by the season"] = books.sized(books.veto(signals, ok), p)
    return out


def snooping(results: pd.DataFrame, benchmark: str) -> dict[str, float | str]:
    """Is the best rule better than the benchmark once the whole search is counted? White's (2000) Reality Check and
    Hansen's (2005) test for superior predictive ability, on monthly results."""
    d = results.drop(columns=benchmark).sub(results[benchmark], axis=0)
    x, n = d.to_numpy(), len(d)
    mean, root = x.mean(axis=0), np.sqrt(n)
    drawn = x[resamples(n)].mean(axis=1)
    spread = root * drawn.std(axis=0)
    best = int(np.argmax(mean / spread))
    top = root * mean.max()
    by_chance = root * (drawn - mean).max(axis=1)
    t = max((root * mean / spread).max(), 0.0)
    centre = np.where(root * mean / spread >= -np.sqrt(2 * np.log(np.log(n))), mean, 0.0)
    t_by_chance = np.maximum(root * (drawn - centre) / spread, 0.0).max(axis=1)
    own = root * (drawn[:, best] - mean[best]) / spread[best]
    return {"rules": d.shape[1] + 1, "months": n, "best": str(d.columns[best]), "benchmark": benchmark,
            "p_alone": float((own >= t).mean()), "p_reality_check": float((by_chance >= top).mean()),
            "p_spa": float((t_by_chance >= t).mean())}


def picked(results: pd.DataFrame, start: pd.Period | None = None) -> pd.DataFrame:
    """The rule with the best Sharpe ratio so far, chosen anew every January and held for the year: one row a month."""
    start = results.index[0] + 12 * WARM_UP if start is None else start
    rows, rule = [], None
    for month in results.index[results.index >= start]:
        if rule is None or month.month == 1:
            past = results[results.index < month]
            rule = past.columns[int(np.argmax(sharpe(past.to_numpy())))]
        rows.append({"month": month, "rule": rule, "result": results.at[month, rule]})
    return pd.DataFrame(rows).set_index("month")
