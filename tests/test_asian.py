import numpy as np
import pytest

from pricer import (
    asian_price_mc,
    black_scholes_price,
    geometric_asian_price,
    simulate_gbm_paths,
)
from pricer.estimators import summarise

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)


def test_one_monitoring_date_reduces_to_black_scholes():
    for option_type in ("call", "put"):
        asian = geometric_asian_price(**BASE, n_steps=1, option_type=option_type)
        assert asian == pytest.approx(black_scholes_price(**BASE, option_type=option_type), abs=1e-9)


@pytest.mark.parametrize("n_steps", [1, 4, 12, 50])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_geometric_closed_form_matches_direct_simulation(n_steps, option_type):
    """Check the closed form against an independent brute-force simulation of the payoff."""
    paths = simulate_gbm_paths(
        BASE["S0"], BASE["T"], BASE["r"], BASE["sigma"], n_steps, 200_000, seed=21
    )
    geometric_mean = np.exp(np.log(paths).mean(axis=1))
    intrinsic = (
        np.maximum(geometric_mean - BASE["K"], 0)
        if option_type == "call"
        else np.maximum(BASE["K"] - geometric_mean, 0)
    )
    price, se = summarise(np.exp(-BASE["r"] * BASE["T"]) * intrinsic)
    exact = geometric_asian_price(**BASE, n_steps=n_steps, option_type=option_type)
    assert abs(price - exact) < 4 * se


def test_geometric_put_call_parity():
    n = 20
    call = geometric_asian_price(**BASE, n_steps=n, option_type="call")
    put = geometric_asian_price(**BASE, n_steps=n, option_type="put")
    mean_shift = (BASE["r"] - 0.5 * BASE["sigma"] ** 2) * BASE["T"] * (n + 1) / (2 * n)
    var_g = BASE["sigma"] ** 2 * BASE["T"] * (n + 1) * (2 * n + 1) / (6 * n**2)
    forward = BASE["S0"] * np.exp(mean_shift + 0.5 * var_g)
    assert call - put == pytest.approx(np.exp(-BASE["r"] * BASE["T"]) * (forward - BASE["K"]), abs=1e-10)


def test_arithmetic_asian_lies_between_geometric_and_european():
    n = 50
    geometric = geometric_asian_price(**BASE, n_steps=n)
    european = black_scholes_price(**BASE)
    price, se = asian_price_mc(**BASE, n_steps=n, n_paths=100_000, seed=2, control_variate=True)
    assert geometric < price - 4 * se      # arithmetic mean >= geometric mean on every path
    assert price + 4 * se < european       # averaging reduces effective volatility


def test_control_variate_slashes_standard_error():
    kwargs = dict(**BASE, n_steps=50, n_paths=50_000, seed=42)
    _, se_plain = asian_price_mc(**kwargs)
    _, se_anti = asian_price_mc(**kwargs, antithetic=True)
    _, se_cv = asian_price_mc(**kwargs, control_variate=True)
    assert se_anti < se_plain
    assert se_cv < se_plain / 10


@pytest.mark.parametrize("flags", [dict(), dict(antithetic=True), dict(control_variate=True),
                                   dict(antithetic=True, control_variate=True)])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_all_variants_agree_with_a_high_precision_reference(flags, option_type):
    reference, ref_se = asian_price_mc(
        **BASE, n_steps=20, n_paths=400_000, option_type=option_type, seed=99, control_variate=True
    )
    price, se = asian_price_mc(
        **BASE, n_steps=20, n_paths=100_000, option_type=option_type, seed=5, **flags
    )
    assert abs(price - reference) < 4 * np.hypot(se, ref_se)


def test_reported_standard_error_matches_empirical_spread():
    """With the control variate, the reported SE must match the real spread across seeds."""
    prices, ses = [], []
    for seed in range(300):
        p, se = asian_price_mc(**BASE, n_steps=12, n_paths=2_000, seed=seed, control_variate=True)
        prices.append(p)
        ses.append(se)
    assert np.mean(ses) == pytest.approx(np.std(prices, ddof=1), rel=0.15)


def test_seed_reproducibility():
    a = asian_price_mc(**BASE, n_steps=10, n_paths=1000, seed=4, control_variate=True)
    b = asian_price_mc(**BASE, n_steps=10, n_paths=1000, seed=4, control_variate=True)
    assert a == b


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        geometric_asian_price(**BASE, n_steps=0)
    with pytest.raises(ValueError):
        geometric_asian_price(**{**BASE, "sigma": 0}, n_steps=5)
    with pytest.raises(ValueError):
        asian_price_mc(**BASE, n_steps=5, n_paths=11, antithetic=True)
    with pytest.raises(ValueError):
        asian_price_mc(**BASE, n_steps=5, n_paths=100, option_type="straddle")
