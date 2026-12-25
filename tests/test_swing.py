import numpy as np
import pandas as pd
import pytest
from conftest import flat_bars, market_panel

from signalscore import books, prices, signals, swing
from signalscore.swing import Rule


@pytest.mark.parametrize(("side", "bar", "fill"), [
    (1, (9.0, 10.0, 8.0), 9.0),             # a gap through the stop
    (1, (10.0, 12.5, 9.4), 9.5),            # both levels in one bar: the stop comes first
    (1, (10.0, 12.5, 9.8), 12.0),
    (1, (12.3, 12.6, 12.1), 12.3),          # a gap through the target
    (1, (10.0, 11.0, 9.8), None),
    (-1, (11.0, 11.0, 10.0), 11.0),
    (-1, (10.0, 10.2, 7.5), 8.0),
    (-1, (10.0, 10.2, 9.0), None),
])
def test_where_a_stop_and_a_target_are_filled(side, bar, fill):
    stop, target = (9.5, 12.0) if side > 0 else (10.5, 8.0)
    assert swing._filled(side, *bar, stop, target) == fill


def quiet(days=40, level=100.0):
    x = np.full((days, 1), level)
    return prices.Bars(x.copy(), x + 0.5, x - 0.5, x.copy(), x.copy())


def votes(days=40, **changes):
    c = {name: np.zeros((days, 1)) for name in (*swing.CONDITIONS, "kijun")}
    for name, (at, value) in changes.items():
        c[name][at, 0] = value
    return c


def play(b, c, cost=0.0, rolled=None):
    n = len(b.close)
    return swing.trades(b, 0, c, np.ones(n), np.ones(n), np.zeros(n, bool) if rolled is None else rolled,
                        Rule(3, 2.0, 3.0), cost)


BULL = {"tenkan": (2, 1), "cloud": (2, 1), "lag": (2, 1)}


def test_a_signal_is_filled_at_the_next_open_and_closed_at_the_target():
    b = quiet()
    b.open[3], b.high[3] = 101.0, 101.5
    b.high[6] = 104.5
    r = play(b, votes(**BULL))
    assert np.flatnonzero(r).tolist() == [3, 6]
    assert r[3] == pytest.approx((100 - 101) / 101)
    assert r.sum() == pytest.approx(104 / 101 - 1)              # three ATRs above the entry


def test_a_gap_through_the_stop_is_filled_at_the_open():
    b = quiet()
    for x, v in ((b.open, 97.0), (b.high, 97.5), (b.low, 96.5), (b.close, 97.0)):
        x[5] = v
    assert play(b, votes(**BULL)).sum() == pytest.approx(-0.03)


def test_every_position_ends_after_thirty_sessions():
    b = quiet(80)
    b.close[2:, 0] = b.open[2:, 0] = 100 + 0.01 * np.arange(78)
    b.high[2:], b.low[2:] = b.close[2:] + 0.1, b.close[2:] - 0.1
    r = play(b, votes(80, **BULL))
    assert np.flatnonzero(r)[-1] == 33                          # opened at 3, held for thirty closes, sold at the open
    assert r.sum() == pytest.approx((b.open[33, 0] - b.open[3, 0]) / b.open[3, 0])


def test_a_signal_against_the_position_waits_until_the_fifth_session():
    b, c = quiet(), votes(**BULL)
    b.close[4:] = b.open[5:12] = 100.0
    c["season"][4:] = -1.0
    b.open[8], b.low[8], b.high[8] = 101.0, 99.5, 101.0
    assert play(b, c).sum() == pytest.approx(0.01)              # the fifth session is day 7, the way out the next open


def test_costs_of_a_trade_and_of_a_roll():
    b, rolled = quiet(), np.zeros(40, bool)
    b.high[6] = 104.0
    plain = play(b, votes(**BULL))
    rolled[5] = True
    assert (plain - play(b, votes(**BULL), cost=0.001)).sum() == pytest.approx(0.002)
    assert (plain - play(b, votes(**BULL), cost=0.001, rolled=rolled)).sum() == pytest.approx(0.004)


def test_strong_months_are_learned_from_the_years_before(walk):
    months = pd.period_range("1986-01", "2012-12", freq="M")
    x = pd.DataFrame({m: np.where(np.isin(months.month, [1, 2, 3, 4]), 0.05, -0.05) for m in walk.markets}, months)
    x.loc["2005-01":] = -x.loc["2005-01":]
    s = pd.DataFrame(swing.seasons(walk, x), walk.days)[0]
    assert (s.loc["2003-02"] == 1).all() and s.loc["1995-02"].eq(0).all()        # ten years are needed
    assert (s.loc["2005-02"] == 1).all()                                          # the change is not known yet


def test_the_five_conditions_do_not_see_tomorrow(walk):
    history, t = signals.month_returns(walk), 6000
    now = swing.conditions(walk, history)
    later = market_panel(np.where(np.arange(len(walk.r))[:, None] > t, -walk.r, walk.r))
    later.bars = flat_bars(later)
    then = swing.conditions(later, history)
    for name in now:
        assert np.array_equal(now[name][:t + 1], then[name][:t + 1]), name


def test_waiting_for_more_conditions_trades_less(walk):
    r = swing.by_votes(walk, signals.month_returns(walk))
    paid = [r[f"at least {k} of 5"]["trades"].sum() for k in (5, 3)]
    assert 0 < paid[0] < paid[1]


@pytest.fixture(scope="module")
def one():
    p = market_panel(np.full((4000, 2), 1e-9))
    p.bars = prices.Bars(*(np.full((4000, 2), v) for v in (100.0, 101.0, 99.0, 100.0, 1.0)))       # an ATR of 2
    w = np.zeros((len(p.ends) - 1, 2))
    w[5, 0] = 1.0
    return p, w


def drop(p, day, open_, low, close):
    for x, v in ((p.bars.open, open_), (p.bars.low, low), (p.bars.close, close)):
        x[day, 0] = v
    p.r[day, 0] = close / p.bars.close[day - 1, 0] - 1


def test_a_stop_is_filled_at_its_price_and_the_position_is_gone(one):
    p, w = one
    a = p.ends[5]
    drop(p, a + 5, 99.0, 94.0, 97.0)
    drop(p, a + 6, 97.0, 90.0, 90.0)
    assert swing.stopped(w, p, 2.0)["gross"].sum() == pytest.approx(-0.04, abs=1e-6)
    assert swing.stopped(w, p, 2.0, slippage=0.5)["gross"].sum() == pytest.approx(-0.05, abs=1e-6)
    late = swing.stopped(w, p, 2.0, late=True)["gross"].sum()
    assert late == pytest.approx(97 / 100 - 1 + 90 / 97 - 1, abs=1e-6)
    assert swing.stopped(w, p, 20.0)["gross"].sum() == pytest.approx(books.run(w, p)["gross"].sum(), abs=1e-9)
    assert swing.stopped(w, p, 2.0)["trades"].sum() == pytest.approx(books.run(w, p)["trades"].sum())


def test_a_gap_beyond_the_stop_costs_the_whole_gap(one):
    p, w = one
    a = p.ends[5]
    drop(p, a + 5, 92.0, 91.0, 93.0)
    assert swing.stopped(w, p, 2.0)["gross"].sum() == pytest.approx(-0.08, abs=1e-6)


def test_a_stop_is_a_fair_bet_on_a_market_without_memory():
    rng = np.random.default_rng(1)
    steps = rng.normal(0, 0.012 / np.sqrt(200), (5000, 6, 200)).cumsum(axis=2)
    before = np.vstack([np.zeros((1, 6)), steps[:, :, -1].cumsum(axis=0)[:-1]])
    b = prices.Bars(np.exp(before), np.exp(before + np.maximum(steps.max(axis=2), 0)),
                    np.exp(before + np.minimum(steps.min(axis=2), 0)), np.exp(before + steps[:, :, -1]),
                    np.ones((5000, 6)))
    p = market_panel(np.exp(steps[:, :, -1]) - 1, first="1990-01-01", start="1986-01-01", bars=b)
    w = np.ones((len(p.ends) - 1, 6)) * rng.choice([-1, 1], (len(p.ends) - 1, 6)) / 6
    gain = 252 * (swing.stopped(w, p, 2.0)["gross"] - books.run(w, p)["gross"])
    assert abs(gain.mean()) < 3 * gain.std() / np.sqrt(len(gain))
