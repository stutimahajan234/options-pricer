import pytest

from pricer import bs_greeks, monte_carlo_greeks
from pricer.mc_greeks import SUPPORTED

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
N = 300_000


def _cases():
    for option_type in ("call", "put"):
        for method, greeks in SUPPORTED.items():
            for greek in greeks:
                yield option_type, method, greek


@pytest.mark.parametrize("option_type, method, greek", list(_cases()))
def test_estimate_within_four_standard_errors_of_analytical(option_type, method, greek):
    exact = bs_greeks(**BASE, option_type=option_type)[greek]
    estimate, se = monte_carlo_greeks(
        **BASE, n_sims=N, option_type=option_type, method=method, seed=11
    )[greek]
    assert abs(estimate - exact) < 4 * se


def test_each_method_returns_its_supported_greeks():
    for method, greeks in SUPPORTED.items():
        out = monte_carlo_greeks(**BASE, n_sims=1000, method=method, seed=1)
        assert set(out) == set(greeks)
        assert all(se > 0 for _, se in out.values())


def test_otm_and_itm_cases_agree_with_analytical():
    for strike in (85, 115):
        params = {**BASE, "K": strike}
        exact = bs_greeks(**params, option_type="call")
        out = monte_carlo_greeks(**params, n_sims=N, method="pathwise", seed=5)
        for greek in ("delta", "vega", "rho"):
            est, se = out[greek]
            assert abs(est - exact[greek]) < 4 * se


def test_pathwise_and_fd_agree_when_sharing_random_numbers():
    """Same seed => same Z, and FD of a smooth-in-expectation payoff converges to pathwise."""
    pw = monte_carlo_greeks(**BASE, n_sims=N, method="pathwise", seed=9)
    fd = monte_carlo_greeks(**BASE, n_sims=N, method="fd", seed=9)
    for greek in ("delta", "vega", "rho"):
        assert pw[greek][0] == pytest.approx(fd[greek][0], rel=5e-3)


def test_seed_makes_results_reproducible():
    a = monte_carlo_greeks(**BASE, n_sims=5000, method="lr", seed=3)
    b = monte_carlo_greeks(**BASE, n_sims=5000, method="lr", seed=3)
    assert a == b


def test_standard_error_shrinks_like_one_over_sqrt_n():
    _, se_small = monte_carlo_greeks(**BASE, n_sims=10_000, method="pathwise", seed=2)["delta"]
    _, se_large = monte_carlo_greeks(**BASE, n_sims=160_000, method="pathwise", seed=2)["delta"]
    assert se_small / se_large == pytest.approx(4.0, rel=0.1)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        monte_carlo_greeks(**BASE, n_sims=1000, method="magic")
    with pytest.raises(ValueError):
        monte_carlo_greeks(**BASE, n_sims=1)
    with pytest.raises(ValueError):
        monte_carlo_greeks(**{**BASE, "sigma": -0.1}, n_sims=1000)
    with pytest.raises(ValueError):
        monte_carlo_greeks(**BASE, n_sims=1000, option_type="straddle")
