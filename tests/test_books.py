import numpy as np
import pytest
from conftest import market_panel

from signalscore import books, signals


@pytest.fixture(scope="module")
def known(walk):
    s = signals.known(walk)
    return s, books.complete(s, ("trend", "season", "carry", "chart"))


def test_every_book_has_the_same_risk_by_the_past_year(walk, known):
    s, ok = known
    for w in (books.sized(books.alone(s, "season", ok), walk),
              books.sized(books.agree(s, ("trend", "season", "carry"), ok), walk)):
        for i in (0, 50, 100):
            a = walk.ends[i]
            if w[i].any():
                assert (walk.r[a - 251:a + 1] @ w[i]).std() * np.sqrt(252) == pytest.approx(0.10)


def test_positions_shrink_with_volatility(walk, known):
    ok = known[1]
    w = books.sized(np.where(ok, 1.0, 0.0), walk)[10]
    held = w > 0
    assert np.ptp((w * walk.vol[walk.ends[10]])[held]) < 1e-12


def test_waiting_holds_only_what_all_signals_agree_on():
    s = {"a": np.array([[1.0, 0.4, -0.2, 1.0, 0.0]]), "b": np.array([[0.1, -1.0, -1.0, np.nan, 1.0]]),
         "c": np.array([[1.0, 1.0, -0.5, 1.0, 1.0]])}
    ok = books.complete(s, "abc")
    assert ok[0].tolist() == [True, True, True, False, True]
    assert books.agree(s, "abc", ok)[0].tolist() == [1, 0, -1, 0, 0]
    assert books.agree(s, "abc", ok, 2)[0].tolist() == [1, 1, -1, 0, 1]


def test_the_veto_stops_only_what_stands_against_an_outer_fifth():
    s = {"trend": np.array([[1.0, 1.0, -1.0, -1.0]]), "season": np.array([[-0.7, -0.5, 0.7, -1.0]])}
    assert books.veto(s, np.ones((1, 4), bool))[0].tolist() == [0, 1, 0, -1]


def test_a_position_is_traded_at_the_close_after_the_month_end():
    r = np.zeros((4000, 2))
    p = market_panel(r + 1e-9)
    a, b = p.ends[5], p.ends[6]
    w = np.zeros((len(p.ends) - 1, 2))
    w[5, 0] = 1.0
    p.r[[a + 1, a + 2, b + 1, b + 2], 0] = [0.5, 0.01, 0.02, 0.5]
    gross = books.run(w, p)["gross"]
    assert gross.sum() == pytest.approx(0.03, abs=1e-6)          # neither the day of the trade nor the days after it
    p.r[a + 6, 0] = 0.04
    assert books.run(w, p, wait=5)["gross"].sum() == pytest.approx(0.04 + 0.02 + 0.5, abs=1e-6)      # all of it later


def test_a_trade_pays_half_a_round_trip_and_a_roll_a_whole_one():
    p = market_panel(np.full((4000, 2), 1e-9))                  # crude oil and Brent, 6 basis points
    w = np.zeros((len(p.ends) - 1, 2))
    w[5], w[6] = [0.5, -1.0], [0.5, 0.0]
    p.rolled[p.ends[5] + 10, 1] = True
    d = books.run(w, p)
    assert d["trades"].sum() == pytest.approx((1.5 + 1.0 + 0.5) * 3e-4)
    assert d["rolls"].sum() == pytest.approx(6e-4)
    assert d["trades"].iloc[p.ends[5] + 1 - p.first] == pytest.approx(1.5 * 3e-4)
    x = books.monthly(d, times=2.0)
    assert x.sum() == pytest.approx(d["gross"].sum() - 2 * (d["trades"].sum() + d["rolls"].sum()))
    assert len(x) == len(p.months)
