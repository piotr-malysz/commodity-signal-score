import numpy as np
import pytest

from signalscore import theory


@pytest.mark.parametrize("k", range(1, 9))
def test_unanimity_keeps_what_the_closed_form_says(k):
    assert theory.share_kept(k) == pytest.approx(np.sqrt(k) * 2 ** ((1 - k) / 2))
    assert theory.worth(k) == pytest.approx(k**2 * 2.0 ** (1 - k))


def test_two_votes_added_up_are_the_same_book_as_waiting_for_both():
    assert theory.share_kept(2) == pytest.approx(1.0)


@pytest.mark.parametrize(("k", "least", "kept"), [(3, 2, 0.8660), (4, 3, 0.9487), (5, 4, 0.9129), (5, 3, 0.8385)])
def test_other_thresholds(k, least, kept):
    assert theory.share_kept(k, least) == pytest.approx(kept, abs=5e-5)


def test_waiting_for_all_is_never_worth_more_than_with_three_signals():
    worth = [theory.worth(k) for k in range(1, 12)]
    assert int(np.argmax(worth)) + 1 == 3
    assert worth[2] == pytest.approx(2.25)
    assert all(np.diff(worth[2:]) < 0)


@pytest.mark.parametrize(("k", "least"), [(3, 3), (4, 4), (4, 3), (5, 5)])
def test_the_formula_is_what_simulated_books_earn(k, least):
    rng = np.random.default_rng(k)
    s = rng.choice([-1, 1], (1_500_000, k))
    r = 0.05 * s.sum(axis=1) + rng.standard_normal(len(s))
    votes, side = s.sum(axis=1), (s > 0).sum(axis=1) >= least
    side = side.astype(float) - ((s < 0).sum(axis=1) >= least)
    ratio = [x.mean() / np.sqrt((x**2).mean()) for x in (side * r, votes * r)]
    assert ratio[0] / ratio[1] == pytest.approx(theory.share_kept(k, least), abs=0.02)


def test_signals_that_always_agree_lose_nothing_by_waiting():
    chance = np.zeros(8)
    chance[[0, -1]] = 0.5
    assert theory.share_kept(3, chance=chance) == pytest.approx(1.0)


def test_patterns_are_counted_in_the_order_of_the_table():
    votes = np.array([[1, -1, 1], [1, -1, 1], [-1, -1, -1], [1, 1, 1]])
    chance = theory.seen(votes)
    assert chance.sum() == pytest.approx(1.0)
    assert dict(zip(map(tuple, theory.patterns(3)[chance > 0]), chance[chance > 0], strict=True)) == {
        (-1, -1, -1): 0.25, (1, -1, 1): 0.5, (1, 1, 1): 0.25}
