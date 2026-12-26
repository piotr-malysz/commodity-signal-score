import numpy as np
import pandas as pd
import pytest
from conftest import market_panel

from signalscore import data, prices
from signalscore.config import Sample


def rows(stamps, price, held=20101200, ahead=20110300, forward=None):
    n = len(stamps)
    return pd.DataFrame({"DATETIME": pd.to_datetime(stamps), "PRICE": price, "FORWARD": forward or [np.nan] * n,
                         "PRICE_CONTRACT": held, "FORWARD_CONTRACT": ahead})


def test_an_afternoon_price_beats_the_row_of_the_night():
    d = prices.daily(rows(["2005-03-01 23:00", "2012-03-01 11:00", "2012-03-01 19:00", "2012-03-01 23:00",
                           "2012-03-02 10:00", "2012-03-02 23:00", "2012-03-03 23:00"], [1, 2, 3, 4, 5, 6, 7]))
    assert list(d["PRICE"]) == [1, 3, 6]            # the only row; the last of the afternoon; no afternoon; no Saturday


def test_a_roll_earns_the_return_of_the_new_contract():
    d = rows(["2005-01-03", "2005-01-04", "2005-01-05"], [100.0, 121.0, 110.0], [1, 2, 2], [2, 3, 3], [110.0, 0, 0])
    r = prices.across_rolls(d)
    assert np.isnan(r.iloc[0])
    assert list(r.iloc[1:]) == pytest.approx([0.10, 110 / 121 - 1])


def test_a_limit_is_a_largest_move_that_comes_back_to_the_tick():
    rng = np.random.default_rng(0)
    move = np.clip(rng.normal(0, 1.0, 400).round(2), -2.9, 2.9)
    move[[50, 51, 90, 120, 300]] = [3.0, 3.0, -3.0, 3.0, 3.0]
    price = pd.Series(300 + np.cumsum(move), pd.bdate_range("1990-01-01", periods=400))
    held = pd.Series(1, price.index)
    assert list(np.flatnonzero(prices.limit_days(price, held))) == [50, 51, 90, 120]        # around 300 there is one
    price = pd.Series(300 + np.cumsum(rng.normal(0, 1, 400)), price.index)
    assert not prices.limit_days(price, held).any()


def test_limits_seen_from_the_past_do_not_change_when_later_prices_come_in():
    rng = np.random.default_rng(0)
    move = np.clip(rng.normal(0, 1.0, 400).round(2), -2.9, 2.9)
    move[[150, 151, 190, 220, 260]] = [3.0, 3.0, -3.0, 3.0, 3.0]
    price = pd.Series(300 + np.cumsum(move), pd.bdate_range("1990-01-01", periods=400))
    held = pd.Series(1, price.index)
    past = prices.limit_days(price, held, past_only=True)
    assert list(np.flatnonzero(past)) == [220, 260]             # the fourth time is the first that can be recognised
    assert list(np.flatnonzero(prices.limit_days(price, held))) == [150, 151, 190, 220, 260]
    for end in (221, 261, 330):
        assert past.iloc[:end].equals(prices.limit_days(price.iloc[:end], held.iloc[:end], past_only=True))


def test_a_locked_day_is_paid_at_the_next_free_close():
    r = pd.Series([0.01, 0.03, 0.03, -0.02, 0.0])
    out = prices.skip_limits(r, pd.Series([False, True, True, False, False]))
    assert out.isna().tolist() == [False, True, True, False, False]
    assert out.iloc[3] == pytest.approx(1.03 * 1.03 * 0.98 - 1)
    assert (1 + out).prod() == pytest.approx((1 + r).prod())


def test_carry_is_positive_when_the_nearer_contract_is_dearer():
    n = 30
    near = pd.DataFrame({"PRICE": [100.0] * n, "PRICE_CONTRACT": 20100600, "CARRY": 102.0, "CARRY_CONTRACT": 20100300,
                         "FORWARD": 90.0, "FORWARD_CONTRACT": 20100900})
    far = near.assign(CARRY=98.0, CARRY_CONTRACT=20100900)
    assert prices.carry(near).iloc[-1] == pytest.approx(0.08)
    assert prices.carry(far).iloc[-1] == pytest.approx(0.08)
    gap = near.assign(CARRY=np.nan)                             # no price of the contract that is meant for the carry
    assert prices.carry(gap).iloc[-1] == pytest.approx(0.40)


def test_a_market_that_hardly_moves_is_left_out():
    r = 0.01 * np.random.default_rng(0).standard_normal((700, 3))
    r[:, 1] = np.where(np.arange(700) % 3 == 0, 0.0, r[:, 1])
    r[600:, 2] = np.nan
    p = market_panel(r, first="2002-01-01", start="2000-01-03")
    assert p.live[p.ends[0]].tolist() == [True, False, True]
    assert p.live[-1].tolist() == [True, False, False]


def test_the_books_of_a_month_are_set_at_the_end_of_the_month_before(walk):
    assert walk.days[walk.first] == pd.Timestamp("2000-01-03")
    assert walk.ends[0] == walk.first - 1
    assert str(walk.months[0]) == "2000-01"
    assert len(walk.months) == len(walk.ends) - 1
    with pytest.raises(ValueError):
        market_panel(walk.r, first="2002-01-15")


def test_a_path_begins_with_the_first_price():
    r = 0.01 * np.ones((700, 2))
    r[:300, 1] = np.nan
    path = market_panel(r, first="2002-01-01", start="2000-01-03").path
    assert np.isnan(path[:300, 1]).all()
    assert path[-1].tolist() == pytest.approx([700 * np.log(1.01), 400 * np.log(1.01)])


def test_some_markets_can_be_taken_alone(walk):
    p = walk.only(walk.sector != "energy")
    assert "CL" not in p.markets and len(p.markets) == p.r.shape[1] == p.bars.close.shape[1] == p.carry.shape[1]
    assert np.array_equal(p.r[:, 0], walk.r[:, walk.markets.index(p.markets[0])], equal_nan=True)


def test_a_run_reads_nothing_beyond_its_sample(tmp_path, monkeypatch):
    stamps = pd.bdate_range("1999-01-01", "2004-12-31") + pd.Timedelta(hours=23)
    rows(stamps, 100 + np.arange(len(stamps)) * 0.1).to_csv(tmp_path / "x.csv", index=False)
    monkeypatch.setattr(data, "contract_file", lambda market, folder: tmp_path / "x.csv")
    got = data.contracts("CL", "2000-01-01", "2002-06-28")
    assert got["DATETIME"].min() == pd.Timestamp("2000-01-03 23:00")
    assert got["DATETIME"].max() == pd.Timestamp("2002-06-28 23:00")


def test_the_front_contract_jumps_after_its_last_day(monkeypatch):
    days = pd.bdate_range("2018-01-01", "2019-12-31")
    level = 100 + np.sin(np.arange(len(days)) * 0.7) + 10 * (days > "2019-05-21")   # crude oil for June ends on 21 May
    d = pd.DataFrame({"Open": level, "High": level + 1, "Low": level - 1, "Close": level, "Volume": 5}, days)
    monkeypatch.setattr(data, "front", lambda market, start, end, folder: d.loc[start:end])
    monkeypatch.setattr(prices, "AT_YAHOO", ["CL"])
    p = prices.at_yahoo(Sample("2019-01-01", "2019-12-31"))
    t = p.days.get_loc(pd.Timestamp("2019-05-22"))
    assert np.isnan(p.r[t, 0]) and p.rolled[t, 0]
    assert np.nanmax(np.abs(p.r)) < 0.02
    assert p.rolled[p.first:].sum() == 12
    b = p.bars
    assert b.close[t, 0] == pytest.approx(b.close[t - 1, 0])                # no jump in the bars either
    assert (b.high >= b.close).all() and (b.low <= b.close).all()
    assert np.allclose((b.high / b.close)[:, 0], ((level + 1) / level))
