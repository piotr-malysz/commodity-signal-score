import numpy as np
import pandas as pd
import pytest

from signalscore import books, search, signals
from signalscore.stats import sharpe

MONTHS = pd.period_range("2000-01", periods=240, freq="M")


def noise(rules, seed=0, months=MONTHS):
    x = np.random.default_rng(seed).normal(0, 0.03, (len(months), rules))
    return pd.DataFrame(x, months, [f"rule {k}" for k in range(rules)])


def test_four_signals_make_forty_three_rules(walk):
    s = signals.known(walk)
    w = search.rules(s, books.complete(s, ("trend", "season", "carry", "chart")), walk)
    kinds = pd.Series([rule.split(":")[0] for rule in w]).value_counts()
    assert kinds.to_dict() == {"score": 11, "votes": 11, "all agree": 11, "all but one": 5, "alone": 4,
                               "trend, vetoed by the season": 1}
    assert all(x.shape == (len(walk.months), len(walk.markets)) for x in w.values())


def test_a_score_of_one_signal_twice_as_strong_leans_to_it(walk):
    s = signals.known(walk)
    ok = books.complete(s, ("trend", "season"))
    w = search.rules(s, ok, walk, ("trend", "season"))
    score, trend, season = (w[k].ravel() for k in ("score: trend + season", "alone: trend", "alone: season"))
    for part in (trend, season):
        assert np.corrcoef(score, part)[0, 1] > 0.6


def test_the_best_of_many_useless_rules_is_not_taken_for_skill():
    x = noise(30, seed=3)
    r = search.snooping(x, "rule 0")
    assert r["rules"] == 30
    assert r["p_alone"] < 0.10 < r["p_spa"]
    assert r["p_reality_check"] > 0.10


def test_real_skill_survives_the_count():
    x = noise(30, seed=3)
    x["rule 7"] += 0.02
    r = search.snooping(x, "rule 0")
    assert r["best"] == "rule 7"
    assert r["p_spa"] < 0.01 and r["p_reality_check"] < 0.01


def test_a_rule_is_picked_by_its_past_alone_and_kept_for_the_year():
    x = noise(8, seed=1)
    choice = search.picked(x)
    assert choice.index[0] == pd.Period("2005-01", "M")
    assert choice.groupby(choice.index.year)["rule"].nunique().max() == 1
    past = x.loc[:"2009-12"]
    assert choice.loc["2010-05", "rule"] == past.columns[np.argmax(sharpe(past.to_numpy()))]
    changed = x.copy()
    changed.loc["2010-01":] *= -1
    assert search.picked(changed).loc[:"2010-12", "rule"].equals(choice.loc[:"2010-12", "rule"])


def test_a_later_sample_can_learn_from_an_earlier_one():
    x = noise(4)
    choice = search.picked(x, pd.Period("2015-01", "M"))
    assert len(choice) == 60
    assert choice["result"].iloc[0] == pytest.approx(x.at[pd.Period("2015-01", "M"), choice["rule"].iloc[0]])
