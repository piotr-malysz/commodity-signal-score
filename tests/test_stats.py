import numpy as np
import pytest

from signalscore import stats


def test_a_draw_is_made_of_whole_years_that_follow_each_other():
    picks = stats.resamples(100, block=12, draws=50)
    assert picks.shape == (50, 100)
    steps = np.diff(picks[:, :12], axis=1) % 100
    assert (steps == 1).all()


def test_sharpe_ratios_are_for_a_year():
    x = np.array([0.01, 0.03] * 60)
    assert stats.sharpe(x) == pytest.approx(np.sqrt(12) * 2.0)


def test_a_book_against_itself_and_against_a_worse_one():
    x = np.random.default_rng(0).normal(0.01, 0.03, 240)
    assert stats.gap(x, x)["estimate"] == 0.0
    r = stats.gap(x, x - 0.01)
    assert r["estimate"] > 0.8
    assert r["lo90"] > 0 and r["p"] < 0.01
    assert stats.level(x)["lo90"] < stats.level(x)["estimate"] < stats.level(x)["hi90"]


def test_several_pairs_are_averaged():
    x = np.random.default_rng(0).normal(0.01, 0.03, (240, 3))
    y = np.random.default_rng(1).normal(0.00, 0.03, (240, 3))
    both = stats.gap(x, y)["estimate"]
    assert both == pytest.approx(np.mean([stats.gap(x[:, k], y[:, k])["estimate"] for k in range(3)]))


def test_chance_is_measured_right():
    """The one-sided p-value of books without skill is below 10% about one time in ten."""
    rng = np.random.default_rng(2)
    p = [stats.level(rng.normal(0, 0.03, 180))["p"] for _ in range(300)]
    assert np.mean(np.array(p) < 0.10) == pytest.approx(0.10, abs=0.05)
