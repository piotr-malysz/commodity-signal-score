import numpy as np
import pandas as pd
import pytest

from signalscore import after, guard, study
from signalscore.config import SIGNALS


def test_every_vote_adds_the_same_where_signals_are_independent(planted):
    t = after.by_votes(after.after_votes(planted), planted.net.index).set_index("votes")
    assert list(t.index) == [-4, -2, 0, 2, 4]
    assert t["positions"].sum() == planted.ok.sum()
    a_vote = 1e4 * 0.10 * 0.0004 * 21 / (0.012 * np.sqrt(252))          # 44 basis points
    slope = np.polyfit(t.index, t["bp"], 1, w=np.sqrt(t["positions"]))[0]
    assert slope == pytest.approx(a_vote, rel=0.1)
    assert ((t["lo90"] < t["bp"]) & (t["bp"] < t["hi90"])).all()


def test_markets_without_a_side_are_left_out(planted):
    c = study.Case(planted.p, {n: x.copy() for n, x in planted.signals.items()}, planted.ok, {}, {}, planted.net)
    c.signals["season"][:, 3] = 0.0
    t = after.after_votes(c)
    assert len(t) == planted.ok.sum() - planted.ok[:, 3].sum()
    assert set(after.after_votes(c, SIGNALS[:1])["votes"]) == {-1, 1}


def test_decades_cover_the_years_once(planted):
    months = pd.period_range("1981-01", "2024-03", freq="M")
    x = pd.DataFrame(np.random.default_rng(0).normal(0, 0.03, (len(months), planted.net.shape[1])), months,
                     planted.net.columns)
    t = after.by_years(x)
    assert t["years"].tolist() == ["1981-1990", "1991-2001", "2001-2010", "2011-2019", "2020-2024"]
    assert t["months"].tolist() == [120, 127, 113, 108, 51]
    parts = {"holdout": x[:247], "research": x[247:468], "later": x[468:]}
    p = after.pooled(parts).set_index(["years", "hypothesis"])
    assert p.loc[("holdout and later", "H3"), "months"] == 298
    assert p.loc[("all years", "H3"), "months"] == 519
    s = after.stretches(x, 51)
    assert len(s) == 519 - 50
    assert s["add_minus_wait"].iloc[-1] == pytest.approx(t["add_minus_wait"].iloc[-1])
    each, ranks = after.rules(parts)
    assert each["research"].is_monotonic_decreasing
    assert np.allclose(np.diag(ranks[["holdout", "research", "later"]]), 1.0)


def test_the_best_half_years_are_taken_out(planted):
    months = pd.period_range("2001-01", "2004-12", freq="M")
    x = pd.DataFrame({rule: 0.001 * (-1.0) ** np.arange(48) for rule in planted.net}, months)
    x.loc["2002-07":"2002-12"] += 0.05
    x.loc["2004-01":"2004-06"] += 0.02
    t = after.by_halves({"research": x}).set_index("book").loc["season"]
    assert t["best"] == "2002, July to December; 2004, January to June"
    assert t["total_pct"] == pytest.approx(42) and t["best_pct"] == pytest.approx(42)
    assert t["sharpe_without"] == pytest.approx(0.0, abs=1e-9)


def test_calendars_are_split_by_the_years_they_were_learned_from(walk):
    c = study.case(walk)                                        # its markets have fourteen years at the start
    t = after.by_memory(c).set_index("calendar_from")
    assert t.index.tolist() == ["fewer than 20 years", "20 years or more"]
    assert (t["positions"] > 0).all()
    assert t["positions"].sum() == (np.nan_to_num(c.signals["season"])[c.ok] != 0).sum()


def test_the_questions_wait_for_the_scoring(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("signalscore.prices.by_contract", lambda *a, **k: pytest.fail("read the data"))
    with pytest.raises(guard.NotScored):
        after.run()
