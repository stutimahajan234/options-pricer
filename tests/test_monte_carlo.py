import numpy as np
import pytest

from pricer import (
    black_scholes_price,
    monte_carlo_price,
    monte_carlo_price_antithetic,
    monte_carlo_price_antithetic_control_variate,
    monte_carlo_price_control_variate,
)

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
METHODS = [
    monte_carlo_price,
    monte_carlo_price_antithetic,
    monte_carlo_price_control_variate,
    monte_carlo_price_antithetic_control_variate,
]


@pytest.mark.parametrize("fn", METHODS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_price_within_four_standard_errors_of_black_scholes(fn, option_type):
    bs = black_scholes_price(**BASE, option_type=option_type)
    price, se = fn(**BASE, n_sims=200_000, option_type=option_type, seed=7)
    assert abs(price - bs) < 4 * se


@pytest.mark.parametrize("fn", METHODS)
def test_seed_makes_results_reproducible(fn):
    assert fn(**BASE, n_sims=10_000, seed=123) == fn(**BASE, n_sims=10_000, seed=123)


def test_variance_reduction_ordering():
    n = 100_000
    _, se_base = monte_carlo_price(**BASE, n_sims=n, seed=42)
    _, se_anti = monte_carlo_price_antithetic(**BASE, n_sims=n, seed=42)
    _, se_cv = monte_carlo_price_control_variate(**BASE, n_sims=n, seed=42)
    assert se_cv < se_anti < se_base


@pytest.mark.parametrize("fn", METHODS)
def test_reported_standard_error_matches_empirical_spread(fn):
    """Across many seeds, the reported SE should match the real sd of the estimates."""
    prices, ses = [], []
    for seed in range(1000):
        p, se = fn(**BASE, n_sims=2_000, seed=seed)
        prices.append(p)
        ses.append(se)
    assert np.mean(ses) == pytest.approx(np.std(prices, ddof=1), rel=0.08)


def test_monte_carlo_put_call_parity_within_error():
    n = 200_000
    call, se_c = monte_carlo_price_control_variate(**BASE, n_sims=n, option_type="call", seed=3)
    put, se_p = monte_carlo_price_control_variate(**BASE, n_sims=n, option_type="put", seed=4)
    parity = BASE["S0"] - BASE["K"] * np.exp(-BASE["r"] * BASE["T"])
    assert abs((call - put) - parity) < 4 * np.hypot(se_c, se_p)


@pytest.mark.parametrize("fn", METHODS)
def test_invalid_inputs_raise(fn):
    with pytest.raises(ValueError):
        fn(**{**BASE, "sigma": -0.2}, n_sims=1000)
    with pytest.raises(ValueError):
        fn(**BASE, n_sims=1)
    with pytest.raises(ValueError):
        fn(**BASE, n_sims=1000, option_type="straddle")


def test_combined_estimator_beats_each_technique_alone():
    n = 100_000
    _, se_anti = monte_carlo_price_antithetic(**BASE, n_sims=n, seed=42)
    _, se_cv = monte_carlo_price_control_variate(**BASE, n_sims=n, seed=42)
    _, se_both = monte_carlo_price_antithetic_control_variate(**BASE, n_sims=n, seed=42)
    assert se_both < se_cv < se_anti
