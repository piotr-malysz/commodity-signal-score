from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from commodity_swing.stats import deflated_sharpe_ratio, expected_max_sharpe, per_period_sharpe


def test_expected_max_sharpe_grows_with_trials() -> None:
    rng = np.random.default_rng(0)
    few = expected_max_sharpe(rng.normal(0, 0.02, 5))
    many = expected_max_sharpe(rng.normal(0, 0.02, 500))
    assert 0 < few < many
    assert expected_max_sharpe([0.1]) == 0.0


def test_expected_max_sharpe_matches_simulation() -> None:
    rng = np.random.default_rng(1)
    n_trials, sd = 27, 0.03
    maxima = rng.normal(0, sd, (20_000, n_trials)).max(axis=1)
    analytic = expected_max_sharpe(np.full(n_trials, 0.0) + rng.normal(0, sd, n_trials))
    assert analytic == pytest.approx(maxima.mean(), rel=0.35)


def test_dsr_rejects_luck_and_keeps_a_real_edge() -> None:
    rng = np.random.default_rng(2)
    n_days, n_trials = 1000, 27
    noise = pd.DataFrame(rng.normal(0, 0.01, (n_days, n_trials)))
    sharpes = [per_period_sharpe(noise[c]) for c in noise]
    best = noise[int(np.nanargmax(sharpes))]
    assert deflated_sharpe_ratio(best, sharpes) < 0.95

    edge = pd.Series(rng.normal(0.002, 0.01, n_days))
    assert deflated_sharpe_ratio(edge, [*sharpes, per_period_sharpe(edge)]) > 0.99


def test_dsr_handles_degenerate_input() -> None:
    assert np.isnan(deflated_sharpe_ratio(pd.Series([0.0, 0.0, 0.0]), [0.0, 0.1]))
    assert np.isnan(deflated_sharpe_ratio(pd.Series([0.01]), [0.0, 0.1]))
