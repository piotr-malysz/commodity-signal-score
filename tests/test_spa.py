import numpy as np
import pandas as pd

from commodity_swing.spa import spa_test, stationary_bootstrap_indices


def test_stationary_bootstrap_blocks_have_the_right_mean_length():
    idx = stationary_bootstrap_indices(5000, 10.0, 4, np.random.default_rng(0))
    breaks = (np.diff(idx, axis=1) != 1) & ~((idx[:, :-1] == 4999) & (idx[:, 1:] == 0))
    assert abs(idx.shape[1] / (1 + breaks.sum(axis=1)).mean() - 10.0) < 1.5
    assert idx.min() >= 0 and idx.max() < 5000


def test_no_rule_beats_cash_when_all_are_noise():
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.normal(0.0, 0.01, (1500, 27)))
    res = spa_test(rets, draws=300, seed=1)
    assert res.p_spa > 0.1 and res.p_reality_check > 0.1
    assert res.p_naive <= res.p_spa  # the search makes the best rule look better than it is


def test_a_truly_better_rule_is_detected():
    rng = np.random.default_rng(2)
    rets = pd.DataFrame(rng.normal(0.0, 0.01, (1500, 27)))
    rets[5] += 0.002
    res = spa_test(rets, draws=300, seed=2)
    assert res.best == "5"
    assert res.p_spa < 0.05 and res.p_reality_check < 0.05
