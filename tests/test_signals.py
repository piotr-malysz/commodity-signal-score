from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import market_panel

from signalscore import signals


def test_ranks_run_from_minus_one_to_one_and_leave_out_the_unknown():
    x = signals.spread(np.array([[3.0, 1.0, np.nan, 2.0], [np.nan, 5.0, np.nan, np.nan]]))
    assert x[0, [0, 1, 3]].tolist() == [1.0, -1.0, 0.0]
    assert np.isnan(x[0, 2])
    assert x[1, 1] == 0.0


def test_no_signal_sees_the_month_that_it_is_for(walk):
    i, a = 40, walk.ends[40]
    later = walk.r.copy()
    later[a + 1:] = -later[a + 1:] * 1.5
    changed = market_panel(later, carry=np.where(np.arange(len(later))[:, None] > a, 9.0, walk.carry), bars=walk.bars)
    before, after = signals.known(walk), signals.known(changed)
    assert set(before) == {"trend", "season", "carry", "chart", "volume"}
    for name in ("trend", "season", "carry", "chart", "volume"):
        assert np.array_equal(before[name][:i + 1], after[name][:i + 1], equal_nan=True), name


def test_a_season_needs_ten_years_and_only_uses_earlier_ones():
    months = pd.period_range("2000-01", "2012-12", freq="M")
    x = pd.DataFrame({"a": np.where(months.month == 3, 0.12, 0.0), "b": 0.0}, months)
    x.loc["2011-03", "a"] = -5.0
    out = signals.season(x, pd.PeriodIndex(["2009-03", "2010-03", "2010-04", "2011-03"], freq="M"))
    assert np.isnan(out[0]).all()
    assert out[1, 0] == pytest.approx(0.12 - x.loc[:"2010-02", "a"].mean())
    assert out[2, 0] == pytest.approx(-x.loc[:"2010-03", "a"].mean())
    assert out[3, 0] == pytest.approx(0.12 - x.loc[:"2011-02", "a"].mean())
    assert (out[1:, 1] == 0).all()


def test_the_last_years_can_be_taken_alone():
    months = pd.period_range("1980-01", "2012-12", freq="M")
    x = pd.DataFrame({"a": np.where((months.month == 3) & (months.year >= 2000), 0.1, 0.0)}, months)
    whole, recent = (signals.season(x, pd.PeriodIndex(["2012-03"], freq="M"), years)[0, 0] for years in (None, 10))
    assert recent == pytest.approx(0.1 * 11 / 12)
    assert whole < recent


def test_a_calendar_that_never_changes_is_found(seasonal, walk):
    r = signals.month_returns(seasonal)
    truth = r.groupby(r.index.month).mean()
    guess = signals.season(r, seasonal.months)[-12:]
    assert np.corrcoef(guess.ravel(), truth.loc[seasonal.months[-12:].month].to_numpy().ravel())[0, 1] > 0.8


def test_the_trend_is_the_sign_of_the_past_year(walk):
    i, a = 30, walk.ends[30]
    year = np.log1p(walk.r[a - 251:a + 1]).sum(axis=0)
    assert np.array_equal(signals.known(walk)["trend"][i], np.sign(year))


@pytest.mark.parametrize("side", [1, -1])
def test_the_chart_is_all_bull_in_a_steady_rise_and_all_bear_in_a_fall(side):
    p = market_panel(np.full((4000, 2), side * 0.001) * np.random.default_rng(0).uniform(0.5, 1.5, (4000, 2)))
    assert (signals.ichimoku(p)[-1] == side).all()
    assert np.isnan(signals.ichimoku(p)[70]).all()          # the cloud needs 52 sessions, 26 sessions ago


def test_the_volume_follows_the_side_on_which_it_is_traded(walk):
    b = replace(walk.bars, volume=np.where(np.diff(walk.bars.close, axis=0, prepend=walk.bars.close[:1]) > 0, 9.0, 1.0))
    assert (signals.on_balance_volume(b)[100:] == 1).mean() > 0.95


def test_a_month_with_few_prices_has_no_return():
    r = 0.01 * np.random.default_rng(0).standard_normal((4000, 2))
    r[0:15, 0] = np.nan
    x = signals.month_returns(market_panel(r))
    assert np.isnan(x.iloc[0, 0])
    assert x.iloc[0, 1] == pytest.approx(np.log1p(r[:len(pd.bdate_range("1986-01-01", "1986-01-31")), 1]).sum())
