import numpy as np
import pytest

from pricer import simulate_gbm_paths

BASE = dict(S0=100, T=1, r=0.05, sigma=0.2)


def test_shape_and_positivity():
    paths = simulate_gbm_paths(**BASE, n_steps=12, n_paths=500, seed=1)
    assert paths.shape == (500, 12)
    assert np.all(paths > 0)


def test_seed_reproducibility():
    a = simulate_gbm_paths(**BASE, n_steps=5, n_paths=100, seed=7)
    b = simulate_gbm_paths(**BASE, n_steps=5, n_paths=100, seed=7)
    c = simulate_gbm_paths(**BASE, n_steps=5, n_paths=100, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_antithetic_rows_mirror_each_other_exactly():
    n_paths, n_steps = 200, 8
    paths = simulate_gbm_paths(**BASE, n_steps=n_steps, n_paths=n_paths, seed=3, antithetic=True)
    first, second = paths[: n_paths // 2], paths[n_paths // 2:]
    t = BASE["T"] * np.arange(1, n_steps + 1) / n_steps
    drift = (BASE["r"] - 0.5 * BASE["sigma"] ** 2) * t
    # log S_t(Z) + log S_t(-Z) = 2 * (log S0 + drift_t) exactly
    assert np.allclose(np.log(first) + np.log(second), 2 * (np.log(BASE["S0"]) + drift))


def test_discounted_price_is_a_martingale():
    paths = simulate_gbm_paths(**BASE, n_steps=10, n_paths=200_000, seed=5)
    for column, t in ((2, 0.3), (9, 1.0)):
        disc = np.exp(-BASE["r"] * t) * paths[:, column]
        se = disc.std(ddof=1) / np.sqrt(len(disc))
        assert abs(disc.mean() - BASE["S0"]) < 4 * se


def test_terminal_log_moments_match_theory():
    paths = simulate_gbm_paths(**BASE, n_steps=10, n_paths=200_000, seed=6)
    log_return = np.log(paths[:, -1] / BASE["S0"])
    expected_mean = (BASE["r"] - 0.5 * BASE["sigma"] ** 2) * BASE["T"]
    se = log_return.std(ddof=1) / np.sqrt(len(log_return))
    assert abs(log_return.mean() - expected_mean) < 4 * se
    assert log_return.var(ddof=1) == pytest.approx(BASE["sigma"] ** 2 * BASE["T"], rel=0.02)


@pytest.mark.parametrize(
    "bad",
    [dict(S0=0), dict(T=0), dict(sigma=-0.1), dict(n_steps=0), dict(n_paths=1)],
)
def test_invalid_inputs_raise(bad):
    kwargs = {**BASE, "n_steps": 4, "n_paths": 10, **bad}
    with pytest.raises(ValueError):
        simulate_gbm_paths(**kwargs)


def test_antithetic_requires_even_path_count():
    with pytest.raises(ValueError):
        simulate_gbm_paths(**BASE, n_steps=4, n_paths=11, antithetic=True)


def test_dividend_yield_changes_the_forward():
    q = 0.03
    paths = simulate_gbm_paths(**BASE, n_steps=10, n_paths=200_000, seed=9, q=q)
    t = BASE["T"]
    adjusted = np.exp(-(BASE["r"] - q) * t) * paths[:, -1]
    se = adjusted.std(ddof=1) / np.sqrt(len(adjusted))
    assert abs(adjusted.mean() - BASE["S0"]) < 4 * se


def test_zero_yield_leaves_paths_unchanged():
    a = simulate_gbm_paths(**BASE, n_steps=5, n_paths=100, seed=11)
    b = simulate_gbm_paths(**BASE, n_steps=5, n_paths=100, seed=11, q=0.0)
    assert np.array_equal(a, b)
