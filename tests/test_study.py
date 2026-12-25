from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import flat_bars, market_panel, restless

from signalscore import guard, prices, study
from signalscore.config import BY_CONTRACT, SCORE, SIGNALS, Sample
from signalscore.search import name


def verdict(tables, h):
    return tables.set_index("hypothesis").loc[h]


@pytest.fixture(scope="module")
def planted():
    """Four independent signals, each of which moves the month that follows it by the same small amount."""
    rng = np.random.default_rng(8)
    p = market_panel(0.012 * rng.standard_normal((7000, 27)))
    s = {n: rng.choice([-1.0, 1.0], (len(p.months), 27)) for n in SIGNALS}
    drift = 0.0004 * sum(s.values())
    for i, (a, b) in enumerate(zip(p.ends[:-1], p.ends[1:], strict=True)):
        p.r[a + 2:b + 2] += drift[i]
    return study.case(p, known=s)


@pytest.fixture(scope="module")
def nothing(walk):
    return study.case(walk)


def test_the_books_of_every_hypothesis_exist(nothing):
    for _, _, mine, others in study.CLAIMS:
        assert set(mine) | set(others or []) <= set(nothing.net)
    assert len(study.MANY) == 5
    assert set(study.LISTED) <= set(nothing.net)


def test_waiting_costs_independent_signals_what_the_formula_says(planted):
    mean = study.waiting(planted)[1].set_index(["rule", "k"])
    for k in (2, 3, 4):
        x = mean.loc[("all agree", k)]
        assert x["formula"] == pytest.approx([1.0, 0.8660, 0.7071][k - 2], abs=1e-4)
        assert x["formula_as_seen"] == pytest.approx(x["formula"], abs=0.03)
        assert x["kept"] == pytest.approx(x["formula"], abs=0.10)
    v = study.verdicts(study.claims(planted.net, study.search.picked(planted.net)), mean.reset_index())
    assert verdict(v, "H3")["verdict"] == "holds"
    assert verdict(v, "H5")["verdict"] == "holds"
    assert verdict(v, "H4")["estimate"] == pytest.approx(0.0, abs=1e-9)          # these signals only have a side


def test_nothing_is_found_where_nothing_was_planted(nothing):
    c = study.claims(nothing.net, study.search.picked(nothing.net))
    v = study.verdicts(c, study.waiting(nothing)[1])
    assert not (v.loc[v["hypothesis"].isin(["H1", "H2", "H3", "H4"]), "verdict"] == "holds").any()


def test_the_calendar_belongs_to_its_market(seasonal, monkeypatch):
    monkeypatch.setattr(study, "SHUFFLES", 20)
    c = study.case(seasonal)
    t = study.calendar(c)
    lot = t[t["by"] == "calendar of another market"].iloc[0]
    assert study.sharpe(c.net[study.SEASON]) > lot["sharpe"] + 3 * lot["sd"]
    assert lot["p_chance"] == 0.0
    book = c.daily[study.SEASON]["gross"]
    parts = t.groupby("by")["gross_pct"]
    assert parts.sum()["sector"] == pytest.approx(100 * 252 * book.mean())
    whole = c.net.index.month.value_counts().sort_index().to_numpy()
    assert (parts.get_group("month").to_numpy() * whole).sum() == pytest.approx(100 * book.sum())


def test_verdicts_follow_the_rules_that_were_fixed():
    t = pd.DataFrame([{"hypothesis": f"H{k}", "what": "", "book": 1.0, "other": 0.5, "estimate": e, "lo90": 0.0,
                       "hi90": 1.0, "p": p} for k, e, p in ((1, 0.5, 0.04), (2, 0.5, 0.06), (3, -0.1, 0.80))])
    waited = pd.DataFrame([{"rule": "all agree", "k": "3 and 4", "votes": 1.0, "book": 0.8, "kept": 0.80, "lo90": 0.6,
                            "hi90": 1.0, "formula": 0.82}])
    v = study.verdicts(t, waited)
    assert v["verdict"].tolist() == ["holds", "right sign, not proven", "wrong sign", "holds"]
    for kept in (0.60, 0.95, 1.1):                                      # too far from the formula, or nearer to one
        assert verdict(study.verdicts(t, waited.assign(kept=kept)), "H5")["verdict"] == "does not hold"


def test_power_grows_with_the_effect_and_the_sample():
    v = pd.DataFrame([{"hypothesis": h, "what": "", "estimate": e, "lo90": e - 0.3, "hi90": e + 0.3, "p": 0.01}
                      for h, e in (("H1", 0.6), ("H2", 0.3))])
    t = study.power(v).set_index("hypothesis")
    assert t.loc["H1", "holdout, as large"] > t.loc["H2", "holdout, as large"] > t.loc["H2", "holdout, half as large"]
    assert t.loc["H1", "later, as large"] < t.loc["H1", "holdout, as large"]


def test_two_samples_are_weighted_by_their_precision():
    a, b = (pd.DataFrame([{"hypothesis": "H1", "what": "", "estimate": e, "lo90": e - w, "hi90": e + w, "p": 0.1}])
            for e, w in ((0.6, 0.3), (0.0, 0.6)))
    t = study.together(a, b).iloc[0]
    assert t["both"] == pytest.approx(0.6 * 4 / 5)
    assert t["t_of_the_change"] < 0


@pytest.fixture
def small(monkeypatch, tmp_path):
    """The whole command on simulated markets and shorter samples, in an empty folder."""
    rng = np.random.default_rng(4)
    days = pd.bdate_range("1970-01-01", "1996-12-31")
    r = pd.DataFrame(restless(len(days), 12, rng), days, BY_CONTRACT[:12])
    slope = pd.DataFrame(np.cumsum(0.002 * rng.standard_normal(r.shape), axis=0), days, r.columns)

    def simulated(sample, folder=None, carry=True):
        x = r.loc[:sample.end]
        p = prices.panel(x, x.isna(), sample, slope.loc[:sample.end] if carry else None)
        return replace(p, bars=flat_bars(p))

    samples = {"research": Sample("1988-08-01", "1994-12-30"), "holdout": Sample("1982-01-01", "1988-07-29"),
               "later": Sample("1995-01-02", "1996-12-31")}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(study, "SAMPLES", samples)
    monkeypatch.setattr(study, "FRONT", {k: samples[k] for k in ("research", "later")})
    monkeypatch.setattr(study, "SHUFFLES", 3)
    monkeypatch.setattr(study.swing, "LEARN_YEARS", 2)
    monkeypatch.setattr(prices, "by_contract", simulated)
    monkeypatch.setattr(prices, "at_yahoo", lambda sample, folder: simulated(sample, carry=False))
    return tmp_path


def test_a_whole_run_from_the_research_sample_to_the_later_years(small):
    for sample in ("research", "holdout", "later"):
        folder = study.run(sample, folder=small)
        v = pd.read_csv(folder / "verdicts.csv")
        assert v["hypothesis"].tolist() == [f"H{k}" for k in range(1, 7 if sample == "holdout" else 8)]
        assert (folder / "yahoo" / "stops.csv").exists() == (sample != "holdout")
        assert guard.marker(sample).exists() == (sample != "research")
    assert (study.RESULTS / "research" / "power.csv").exists()
    assert len(pd.read_csv(study.RESULTS / "holdout" / "both_samples.csv")) == 5
    chosen = pd.read_csv(study.RESULTS / "later" / "picked.csv")
    assert chosen["month"].iloc[0] == "1995-01"                                 # picked by the research years
    with pytest.raises(guard.AlreadyScored):
        study.run("holdout", folder=small)


def test_capital_that_is_left_idle_does_not_change_the_side(nothing):
    net = study.idle(nothing)
    waits = name("all agree", SCORE)
    assert net[waits].std() < nothing.net[waits].std()
    assert net[waits].corr(nothing.net[waits]) > 0.6
    assert net.drop(columns=[waits, name("all agree", SIGNALS)]).equals(
        nothing.net.drop(columns=[waits, name("all agree", SIGNALS)]))
