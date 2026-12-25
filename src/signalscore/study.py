"""The hypotheses on one sample. Research can be rerun; the holdout and the later years are scored once."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import books, guard, prices, search, signals, swing, theory
from .config import (
    DATA,
    FRONT,
    LEVEL,
    MARKETS,
    MONTHS,
    NEAR,
    RECENT_YEARS,
    RESULTS,
    SAMPLES,
    SCORE,
    SECTORS,
    SEED,
    SHUFFLES,
    SIGNALS,
    STOP_ATRS,
    SWING_STOP,
    WEEK,
    YEAR,
)
from .prices import Panel
from .search import name
from .stats import gap, level, resamples, sharpe, sharpe_draws, summary

TREND, SEASON = name("alone", ("trend",)), name("alone", ("season",))
VETO = "trend, vetoed by the season"
TWO = ("trend", "season")

# hypothesis, what it says, the books, and the books they are held against (None: nothing); several pairs are averaged
MANY = [c for k in (3, 4) for c in combinations(SIGNALS, k)]        # the five combinations of three or four signals
CLAIMS = (
    ("H1", "the calendar earns after costs", [SEASON], None),
    ("H2", "the score of trend, season and carry beats the trend alone", [name("score", SCORE)], [TREND]),
    ("H3", "adding up beats waiting until three or four signals agree (main test)",
     [name("score", c) for c in MANY], [name("all agree", c) for c in MANY]),
    ("H4", "the strength of a signal says more than its vote",
     [name("score", c) for c in MANY], [name("votes", c) for c in MANY]),
)


@dataclass
class Case:
    """One panel with its signals and every rule on them."""
    p: Panel
    signals: dict[str, np.ndarray]
    ok: np.ndarray                      # markets with every signal
    weights: dict[str, np.ndarray]
    daily: dict[str, pd.DataFrame]
    net: pd.DataFrame                   # months in rows, rules in columns, after costs


def case(p: Panel, names=SIGNALS, history: pd.DataFrame | None = None, times: float = 1.0, wait: int = 1,
         known: dict[str, np.ndarray] | None = None) -> Case:
    s = signals.known(p, history) if known is None else known
    ok = books.complete(s, names)
    w = search.rules(s, ok, p, names)
    daily = {rule: books.run(x, p, wait) for rule, x in w.items()}
    return Case(p, s, ok, w, daily, pd.DataFrame({rule: books.monthly(d, times) for rule, d in daily.items()}))


def compared(net: pd.DataFrame, mine: list[str], others: list[str] | None) -> dict[str, float]:
    """The Sharpe ratios of both sides, on average, and their difference."""
    book = float(np.mean(sharpe(net[mine])))
    if others is None:
        return {"book": book, "other": np.nan, **level(net[mine[0]])}
    return {"book": book, "other": float(np.mean(sharpe(net[others]))), **gap(net[mine], net[others])}


# Tables

def coverage(c: Case) -> pd.DataFrame:
    """From when each market had every signal, and for how many months."""
    rows = [{"market": m, "name": MARKETS[m].name, "sector": MARKETS[m].sector,
             "from": c.p.months[np.argmax(c.ok[:, j])], "months": int(c.ok[:, j].sum()),
             "vol_pct": 100 * np.nanstd(c.p.r[c.p.first:, j]) * np.sqrt(YEAR)}
            for j, m in enumerate(c.p.markets) if c.ok[:, j].any()]
    return pd.DataFrame(rows)


def character(c: Case, rules) -> pd.DataFrame:
    """Each book: Sharpe ratio after costs, before them and after twice and four times as much, costs, risk, and how
    much it moves with the trend."""
    rows, trend = [], c.net[TREND]
    for rule in rules:
        d, x, w = c.daily[rule], c.net[rule], c.weights[rule]
        value = (1 + (d["gross"] - d["trades"] - d["rolls"])).cumprod()
        r = level(x)
        rows.append({"book": rule, "sharpe": r["estimate"], "lo90": r["lo90"], "hi90": r["hi90"], "p": r["p"],
                     "before_costs": sharpe(books.monthly(d, 0.0)), "twice_the_costs": sharpe(books.monthly(d, 2.0)),
                     "four_times_the_costs": sharpe(books.monthly(d, 4.0)), "mean_pct": 1200 * x.mean(),
                     "vol_pct": 100 * x.std() * np.sqrt(12), "trades_pct": 100 * d["trades"].mean() * YEAR,
                     "rolls_pct": 100 * d["rolls"].mean() * YEAR, "worst_month_pct": 100 * x.min(),
                     "worst_fall_pct": 100 * float((1 - value / value.cummax().clip(lower=1)).max()),
                     "skew": x.skew(), "markets_held": float((w != 0).sum(axis=1).mean()),
                     "months_flat_pct": 100 * float((w == 0).all(axis=1).mean()),
                     "correlation_with_trend": x.corr(trend)})
    return pd.DataFrame(rows)


def alike(c: Case, names=SIGNALS) -> pd.DataFrame:
    """How often two signals point the same way in a market, and how much their books move together."""
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x, y = np.sign(c.signals[a][c.ok]), np.sign(c.signals[b][c.ok])
            both = (x != 0) & (y != 0)
            rows.append({"signal": a, "other": b, "same_side_pct": 100 * float((x == y)[both].mean()),
                         "correlation_of_results": c.net[name("alone", (a,))].corr(c.net[name("alone", (b,))])})
    return pd.DataFrame(rows)


def waiting(c: Case, names=SIGNALS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """What is left of the Sharpe ratio of the votes once a book waits for agreement, next to the formula for
    independent signals: for every combination, and on average with 90% intervals."""
    rows, picks = [], resamples(len(c.net))
    draws = {rule: sharpe_draws(c.net[rule], picks) for rule in c.net}
    for rule in c.net:
        kind, _, rest = rule.partition(": ")
        if kind not in ("all agree", "all but one"):
            continue
        members = tuple(rest.split(" + "))
        k = len(members)
        least, votes = k if kind == "all agree" else k - 1, name("votes", members)
        side = np.stack([np.sign(c.signals[n][c.ok]) for n in members], axis=1)
        side = side[(side != 0).all(axis=1)]
        rows.append({"rule": kind, "k": k, "signals": rest, "votes": sharpe(c.net[votes]), "book": sharpe(c.net[rule]),
                     "formula": theory.share_kept(k, least),
                     "formula_as_seen": theory.share_kept(k, least, theory.seen(side)), "votes_name": votes,
                     "book_name": rule})
    t = pd.DataFrame(rows)
    t.insert(5, "kept", t["book"] / t["votes"])

    def mean(what, g):
        top, bottom = (np.mean([draws[rule] for rule in g[column]], axis=0) for column in ("book_name", "votes_name"))
        r = summary(g["book"].sum() / g["votes"].sum(), top / bottom)
        return {**what, "combinations": len(g), "votes": g["votes"].mean(), "book": g["book"].mean(),
                "kept": r["estimate"], "lo90": r["lo90"], "hi90": r["hi90"],
                "formula": (g["formula"] * g["votes"]).sum() / g["votes"].sum(),
                "formula_as_seen": (g["formula_as_seen"] * g["votes"]).sum() / g["votes"].sum()}

    means = [mean({"rule": rule, "k": k}, g) for (rule, k), g in t.groupby(["rule", "k"])]
    means.append(mean({"rule": "all agree", "k": "3 and 4"}, t[(t["rule"] == "all agree") & (t["k"] > 2)]))
    return t.drop(columns=["votes_name", "book_name"]), pd.DataFrame(means)


def calendar(c: Case) -> pd.DataFrame:
    """Where the season earns: what each sector and each month of the calendar added, and what the book makes when
    every market is given the calendar of another one."""
    w, p = c.weights[SEASON], c.p
    held = np.zeros(p.r.shape)
    for i, (a, b) in enumerate(zip(p.ends[:-1], p.ends[1:], strict=True)):
        held[a + 2:b + 2] = w[i]
    earned = pd.DataFrame(held * np.nan_to_num(p.r), p.days, p.markets).iloc[p.first:]
    rows = [{"by": "sector", "group": s, "gross_pct": 100 * YEAR * earned.loc[:, p.sector == s].sum(axis=1).mean()}
            for s in SECTORS if (p.sector == s).any()]
    month = earned.sum(axis=1).groupby(earned.index.to_period("M")).sum()
    rows += [{"by": "month", "group": k, "gross_pct": 100 * x.mean()} for k, x in month.groupby(month.index.month)]
    rng, real = np.random.default_rng(SEED), sharpe(c.net[SEASON])
    lot = [sharpe(books.monthly(books.run(books.sized(
        np.where(c.ok, np.nan_to_num(c.signals["season"][:, rng.permutation(len(p.markets))]), 0.0), p), p)))
        for _ in range(SHUFFLES)]
    rows.append({"by": "calendar of another market", "group": "Sharpe ratio, mean of the draws", "sharpe": np.mean(lot),
                 "sd": np.std(lot), "p_chance": float((np.array(lot) >= real).mean())})
    return pd.DataFrame(rows)


def idle(c: Case) -> pd.DataFrame:
    """The books that wait, with the capital left idle where signals disagree: each position as large as if all markets
    were held."""
    net = c.net.copy()
    for names in (SCORE, SIGNALS):
        full = books.sized(np.where(c.ok, 1.0, 0.0), c.p)
        side = books.agree(c.signals, names, c.ok)
        net[name("all agree", names)] = books.monthly(books.run(np.abs(full) * side, c.p))
    return net


def robustness(c: Case, history: pd.DataFrame) -> pd.DataFrame:
    """H1 to H4 under other choices."""
    p = c.p
    recent = c.signals | {"season": signals.spread(np.where(
        np.isfinite(c.signals["season"]), signals.season(history[p.markets], p.months, RECENT_YEARS), np.nan))}
    rank = c.signals | {"trend": signals.spread(np.where(np.isfinite(c.signals["trend"]), signals.moved(p), np.nan))}
    versions = {"main": c.net}
    versions |= {f"{label} the costs": pd.DataFrame({k: books.monthly(d, times) for k, d in c.daily.items()})
                 for label, times in (("without", 0.0), ("twice", 2.0), ("four times", 4.0))}
    versions |= {"traded a week later": case(p, known=c.signals, wait=WEEK).net, "capital left idle while waiting":
                 idle(c), f"season of the last {RECENT_YEARS} years": case(p, known=recent).net,
                 "trend as a rank across markets": case(p, known=rank).net}
    for s in SECTORS:
        keep = p.sector != s
        versions[f"without {s}"] = case(p.only(keep), history=history).net
    rows = []
    for version, net in versions.items():
        row = {"version": version}
        for h, _, mine, others in CLAIMS:
            r = compared(net, mine, others)
            row |= {h: r["estimate"], f"{h}, lo90": r["lo90"], f"{h}, hi90": r["hi90"], f"{h}, p": r["p"]}
        rows.append(row)
    return pd.DataFrame(rows)


# Everything on one sample

LISTED = [TREND, SEASON, name("alone", ("carry",)), name("alone", ("chart",)),
          *(name(kind, SCORE) for kind in ("score", "votes", "all but one", "all agree")), VETO,
          *(name(kind, SIGNALS) for kind in ("score", "votes", "all but one", "all agree")), name("score", TWO)]


def compute(p: Panel, before: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Every table of one sample; ``before`` holds monthly results of earlier years from which a rule can be picked."""
    history = signals.month_returns(p)
    c = case(p, history=history)
    every_market = books.run(books.sized(np.nan_to_num(c.signals["trend"]), p), p)
    t = {"coverage": coverage(c), "books": character(c, LISTED), "alike": alike(c)}
    t["books"] = pd.concat([t["books"], pd.DataFrame([{
        "book": "alone: trend, in every market", "sharpe": sharpe(books.monthly(every_market)),
        "before_costs": sharpe(books.monthly(every_market, 0.0))}])])
    t["waiting"], t["waiting_mean"] = waiting(c)
    t["calendar"], t["robustness"] = calendar(c), robustness(c, history)
    t["rules"] = pd.DataFrame({"rule": c.net.columns, "sharpe": sharpe(c.net.to_numpy())}).sort_values(
        "sharpe", ascending=False)
    t["snooping"] = pd.DataFrame([search.snooping(c.net, TREND)])
    long = c.net if before is None else pd.concat([before, c.net])
    choice = search.picked(long, None if before is None else c.net.index[0])
    t["picked"] = choice.reset_index()
    t["claims"] = claims(c.net, choice)
    t["monthly"] = c.net.rename_axis("month").reset_index()
    t["verdicts"] = verdicts(t["claims"], t["waiting_mean"])
    return t


def claims(net: pd.DataFrame, choice: pd.DataFrame) -> pd.DataFrame:
    """One line for every hypothesis that compares books."""
    rows = [{"hypothesis": h, "what": what, **compared(net, mine, others), "months": len(net)}
            for h, what, mine, others in CLAIMS]
    both = pd.DataFrame({"score": net[name("score", SCORE)], "picked": choice["result"]}).dropna()
    rows.append({"hypothesis": "H6", "what": "the score beats the rule with the best past",
                 **compared(both, ["score"], ["picked"]), "months": len(both)})
    return pd.DataFrame(rows)


def at_yahoo(sample: str, history: pd.DataFrame, folder: Path = DATA) -> dict[str, pd.DataFrame]:
    """The second source: front contracts with highs, lows and volume, but without carry. What does not need the carry
    is repeated, and the stops, the volume and the swing model are only here."""
    p = prices.at_yahoo(FRONT[sample], folder)
    history = history.combine_first(signals.month_returns(p))
    c = case(p, (*TWO, "chart", "volume"), history)
    two, three = name("score", TWO), (*TWO, "chart")
    pairs = (("H1", "the calendar earns after costs", [SEASON], None),
             ("H2", "the score of trend and season beats the trend alone", [two], [TREND]),
             ("H3", "adding up beats waiting until trend, season and chart agree", [name("score", three)],
              [name("all agree", three)]),
             ("H4", "the strength of these three says more than their votes", [name("score", three)],
              [name("votes", three)]),
             ("", "the volume earns after costs", [name("alone", ("volume",))], None))
    t = {"coverage": coverage(c),
         "books": character(c, [TREND, SEASON, name("alone", ("chart",)), name("alone", ("volume",)), two, VETO]),
         "claims": pd.DataFrame([{"hypothesis": h, "what": what, **compared(c.net, a, b)} for h, what, a, b in pairs])}
    t["stops"] = stops(c.weights[two], p)
    t["swing"] = as_it_was(p, history)
    return t


def stops(w: np.ndarray, p: Panel) -> pd.DataFrame:
    """What an ATR stop adds to the score, by the price at which it is filled."""
    base, rows = books.monthly(books.run(w, p)), []
    for atrs in STOP_ATRS:
        for fill, options in {"at the stop": {}, "at the stop, a tenth of an ATR of slippage": {"slippage": 0.1},
                              "at the next close": {"late": True}}.items():
            x = books.monthly(swing.stopped(w, p, atrs, **options))
            rows.append({"stop_atrs": atrs, "filled": fill, "sharpe_without": sharpe(base), "sharpe_with": sharpe(x),
                         **gap(x, base)})
    return pd.DataFrame(rows)


def as_it_was(p: Panel, history: pd.DataFrame) -> pd.DataFrame:
    """The swing model on futures: its rule picked every January by the past, the rule it came with, and its five
    conditions without stops."""
    month = p.days.to_period("M")
    results = pd.DataFrame({str(rule): x.groupby(month).sum() for rule, x in swing.grid(p, history).items()})
    seen = results.loc[pd.Period(SAMPLES["research"].start, "M"):]
    start = max(p.months[0], seen.index[0] + 12 * swing.LEARN_YEARS)
    choice = search.picked(seen, start)
    rows = [{"model": "rule picked every January by its past", "from": start, **level(choice["result"])},
            {"model": "all five conditions, stop 2 ATR, target 3 ATR", "from": start,
             **level(results.loc[start:, str(swing.Rule())])}]
    for rule, d in swing.by_votes(p, history).items():
        d = d.iloc[p.first:]
        rows.append({"model": f"no stops, renewed daily: {rule}", "from": p.months[0],
                     "before_costs": sharpe(books.monthly(d, 0.0)), "formula": swing.formula().get(rule),
                     **level(books.monthly(d))})
    return pd.DataFrame(rows)


# Verdicts

def _verdict(value: float, passed: bool) -> str:
    return "holds" if passed else "right sign, not proven" if value > 0 else "wrong sign"


def verdicts(t: pd.DataFrame, waited: pd.DataFrame) -> pd.DataFrame:
    """One line per hypothesis, by the rules that were fixed before the holdout was scored."""
    rows = [{**{k: r[k] for k in ("hypothesis", "what", "book", "other", "estimate", "lo90", "hi90", "p")},
             "verdict": _verdict(r["estimate"], r["p"] < LEVEL)} for r in t.to_dict("records")]
    w = waited[waited["k"].astype(str) == "3 and 4"].iloc[0]
    good = abs(w["kept"] - w["formula"]) <= NEAR and abs(w["kept"] - w["formula"]) < abs(w["kept"] - 1)
    rows.append({"hypothesis": "H5", "what": "waiting costs what the formula says: share of the Sharpe ratio left",
                 "book": w["book"], "other": w["votes"], "estimate": w["kept"], "lo90": w["lo90"], "hi90": w["hi90"],
                 "formula": w["formula"], "verdict": "holds" if good else "does not hold"})
    return pd.DataFrame(rows).sort_values("hypothesis", ignore_index=True)


def stop_verdict(t: pd.DataFrame) -> pd.DataFrame:
    """H7, on the front contracts."""
    r = t[(t["stop_atrs"] == SWING_STOP) & (t["filled"] == "at the stop")].iloc[0]
    return pd.DataFrame([{"hypothesis": "H7", "what": f"a stop at {SWING_STOP:g} ATR, filled at its price, helps",
                          "book": r["sharpe_with"], "other": r["sharpe_without"], "estimate": r["estimate"],
                          "lo90": r["lo90"], "hi90": r["hi90"], "p": r["p"],
                          "verdict": _verdict(r["estimate"], r["p"] < LEVEL)}])


def power(v: pd.DataFrame) -> pd.DataFrame:
    """Chance that a test passes on the other samples if the effect is as large as here, or half as large."""
    rows, shares = [], {"as large": 1.0, "half as large": 0.5}
    for r in v.dropna(subset=["p"]).itertuples():
        t = r.estimate / ((r.hi90 - r.lo90) / 3.29)
        rows.append({"hypothesis": r.hypothesis, "what": r.what, "t_here": t}
                    | {f"{name}, {label}": norm.cdf(share * t * np.sqrt(MONTHS[name] / MONTHS["research"])
                                                    - norm.ppf(1 - LEVEL))
                       for name in ("holdout", "later") for label, share in shares.items()})
    return pd.DataFrame(rows)


def together(research: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Both samples side by side, and their average weighted by precision. The research sample shaped the tests, so the
    average flatters them."""
    rows, b = [], holdout.set_index("hypothesis")
    for a in research.dropna(subset=["p"]).itertuples():
        if a.hypothesis not in b.index:
            continue
        other = b.loc[a.hypothesis]
        se = np.array([(a.hi90 - a.lo90) / 3.29, (other["hi90"] - other["lo90"]) / 3.29])
        both = np.average([a.estimate, other["estimate"]], weights=1 / se**2)
        rows.append({"hypothesis": a.hypothesis, "what": a.what, "research": a.estimate, "holdout": other["estimate"],
                     "t_of_the_change": (other["estimate"] - a.estimate) / np.hypot(*se), "both": both,
                     "t_of_both": both * np.sqrt((1 / se**2).sum())})
    return pd.DataFrame(rows)


# Runs

def _write(tables: dict[str, pd.DataFrame], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for title, table in tables.items():
        table.to_csv(out / f"{title}.csv", index=False, float_format="%.6g")
    return out


def monthly_results(sample: str, results: Path = RESULTS) -> pd.DataFrame:
    t = pd.read_csv(results / sample / "monthly.csv")
    return t.set_index(pd.PeriodIndex(t.pop("month"), freq="M"))


def run(sample: str, force: bool = False, reason: str = "", folder: Path = DATA) -> Path:
    """One sample: prices contract by contract, and the front contracts of Yahoo as a second source where they reach."""
    guard.require_unscored(sample, force)
    p = prices.by_contract(SAMPLES[sample], folder)
    tables = compute(p, monthly_results("research") if sample == "later" else None)
    if sample in FRONT:
        second = at_yahoo(sample, signals.month_returns(p), folder)
        tables["verdicts"] = pd.concat([tables["verdicts"], stop_verdict(second["stops"])], ignore_index=True)
        _write(second, RESULTS / sample / "yahoo")
    if sample == "research":
        tables["power"] = power(tables["verdicts"])
    if sample == "holdout":
        tables["both_samples"] = together(pd.read_csv(RESULTS / "research" / "verdicts.csv"), tables["verdicts"])
    out = _write(tables, RESULTS / sample)
    guard.mark_scored(sample, note=reason)
    return out
