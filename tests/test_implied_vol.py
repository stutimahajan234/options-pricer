import itertools

import numpy as np
import pytest

from pricer import black_scholes_price, bs_greeks, implied_volatility
from pricer.implied_vol import price_bounds

SIGMAS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0]
MONEYNESS = [0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.6, 2.0]
EXPIRIES = [0.02, 0.1, 0.5, 1, 3]
RATES = [0.0, 0.05]
S0 = 100


def _grid():
    """Yield (sigma, K, T, r, option_type, price) for every quotable grid point."""
    for sigma, m, T, r, ot in itertools.product(SIGMAS, MONEYNESS, EXPIRIES, RATES, ("call", "put")):
        K = S0 * m
        price = black_scholes_price(S0, K, T, r, sigma, ot)
        lower, upper = price_bounds(S0, K, T, r, ot)
        if lower + 1e-10 < price < upper - 1e-10:  # skip prices that round to the bounds
            yield sigma, K, T, r, ot, price


def test_known_value():
    assert implied_volatility(10.4506, 100, 100, 1, 0.05, "call") == pytest.approx(0.2, abs=1e-4)


def test_round_trip_over_wide_grid():
    """price -> implied vol -> price must reproduce the price everywhere; sigma
    itself must be recovered wherever the price is sensitive to it (vega not tiny)."""
    n_cases, failures = 0, []
    for sigma, K, T, r, ot, price in _grid():
        n_cases += 1
        iv = implied_volatility(price, S0, K, T, r, ot)
        price_err = abs(black_scholes_price(S0, K, T, r, iv, ot) - price)
        vega = bs_greeks(S0, K, T, r, sigma, ot)["vega"]
        sigma_ok = vega < 1e-2 or abs(iv - sigma) < 1e-6 * max(1.0, sigma)
        if price_err > 1e-9 or not sigma_ok:
            failures.append((sigma, K, T, r, ot, iv, price_err))
    assert n_cases >= 900
    assert failures == []


def test_call_and_put_with_parity_consistent_prices_give_same_vol():
    K, T, r, sigma = 110, 0.75, 0.04, 0.33
    call = black_scholes_price(S0, K, T, r, sigma, "call")
    put = call - S0 + K * np.exp(-r * T)  # put-call parity
    assert implied_volatility(call, S0, K, T, r, "call") == pytest.approx(
        implied_volatility(put, S0, K, T, r, "put"), abs=1e-7
    )


def test_implied_vol_increases_with_price():
    prices = np.linspace(6, 25, 12)  # above the ~4.88 no-arbitrage lower bound
    vols = [implied_volatility(p, 100, 100, 1, 0.05, "call") for p in prices]
    assert vols == sorted(vols)


def test_very_high_volatility_is_found():
    price = black_scholes_price(100, 100, 1, 0.05, 6.0, "call")
    assert implied_volatility(price, 100, 100, 1, 0.05, "call") == pytest.approx(6.0, abs=1e-6)


def test_newton_is_much_faster_than_bisection():
    newton, bisect = [], []
    for _, K, T, r, ot, price in _grid():
        newton.append(implied_volatility(price, S0, K, T, r, ot, return_iterations=True)[1])
        bisect.append(
            implied_volatility(price, S0, K, T, r, ot, use_newton=False, return_iterations=True)[1]
        )
    assert np.mean(newton) <= 10
    assert np.mean(bisect) / np.mean(newton) > 3


def test_atm_converges_in_few_iterations():
    _, iters = implied_volatility(10.4506, 100, 100, 1, 0.05, "call", return_iterations=True)
    assert iters <= 6


def test_deep_otm_low_vega_still_matches_price():
    """Tiny vega makes Newton unreliable; the bisection fallback must still converge."""
    K, T, r, sigma = 200, 0.1, 0.05, 0.3
    price = black_scholes_price(S0, K, T, r, sigma, "call")
    iv = implied_volatility(price, S0, K, T, r, "call")
    assert abs(black_scholes_price(S0, K, T, r, iv, "call") - price) < 1e-12


def test_price_bounds_are_enforced():
    lower, upper = price_bounds(100, 90, 1, 0.05, "call")
    for bad in (lower, lower - 1.0, upper, upper + 1.0, -5.0, 0.0):
        with pytest.raises(ValueError):
            implied_volatility(bad, 100, 90, 1, 0.05, "call")
    lower_p, upper_p = price_bounds(100, 110, 1, 0.05, "put")
    for bad in (lower_p, upper_p, upper_p + 0.5):
        with pytest.raises(ValueError):
            implied_volatility(bad, 100, 110, 1, 0.05, "put")


@pytest.mark.parametrize("bad_price", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_price_raises(bad_price):
    with pytest.raises(ValueError):
        implied_volatility(bad_price, 100, 100, 1, 0.05, "call")


@pytest.mark.parametrize("bad", [dict(S0=0), dict(K=-1), dict(T=0), dict(option_type="straddle")])
def test_invalid_inputs_raise(bad):
    args = dict(price=10.0, S0=100, K=100, T=1, r=0.05, option_type="call")
    with pytest.raises(ValueError):
        implied_volatility(**{**args, **bad})


def test_return_iterations_gives_tuple():
    out = implied_volatility(10.4506, 100, 100, 1, 0.05, "call", return_iterations=True)
    assert isinstance(out, tuple) and len(out) == 2 and out[1] >= 1
