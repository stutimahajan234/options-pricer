import numpy as np
import pytest

from pricer import black_scholes_price, bs_greeks

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
CASES = [
    BASE,
    dict(S0=100, K=90, T=0.5, r=0.03, sigma=0.3),
    dict(S0=80, K=100, T=2, r=0.0, sigma=0.25),
    dict(S0=120, K=100, T=0.25, r=0.06, sigma=0.15),
]


def _central_diff(fn, x, h):
    return (fn(x + h) - fn(x - h)) / (2 * h)


def test_known_reference_values():
    call = bs_greeks(**BASE, option_type="call")
    put = bs_greeks(**BASE, option_type="put")
    assert call["delta"] == pytest.approx(0.6368, abs=1e-4)
    assert put["delta"] == pytest.approx(-0.3632, abs=1e-4)
    assert call["gamma"] == pytest.approx(0.018762, abs=1e-6)
    assert call["vega"] == pytest.approx(37.5240, abs=1e-3)
    assert call["theta"] == pytest.approx(-6.4140, abs=1e-3)
    assert put["theta"] == pytest.approx(-1.6579, abs=1e-3)
    assert call["rho"] == pytest.approx(53.2325, abs=1e-3)
    assert put["rho"] == pytest.approx(-41.8905, abs=1e-3)


@pytest.mark.parametrize("params", CASES)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greeks_match_finite_differences_of_price(params, option_type):
    """Each analytical Greek must equal a numerical derivative of the BS price."""
    g = bs_greeks(**params, option_type=option_type)
    price = lambda **kw: black_scholes_price(**{**params, **kw}, option_type=option_type)

    S0, T, r, sigma = params["S0"], params["T"], params["r"], params["sigma"]
    assert g["delta"] == pytest.approx(_central_diff(lambda x: price(S0=x), S0, 1e-4 * S0), rel=1e-5)
    assert g["vega"] == pytest.approx(_central_diff(lambda x: price(sigma=x), sigma, 1e-5), rel=1e-5)
    assert g["rho"] == pytest.approx(_central_diff(lambda x: price(r=x), r, 1e-6), rel=1e-5)
    assert g["theta"] == pytest.approx(-_central_diff(lambda x: price(T=x), T, 1e-5), rel=1e-5)

    h = 1e-3 * S0
    second = (price(S0=S0 + h) - 2 * price() + price(S0=S0 - h)) / h**2
    assert g["gamma"] == pytest.approx(second, rel=1e-3)


@pytest.mark.parametrize("params", CASES)
def test_put_call_relations(params):
    c = bs_greeks(**params, option_type="call")
    p = bs_greeks(**params, option_type="put")
    K, T, r = params["K"], params["T"], params["r"]
    assert c["delta"] - p["delta"] == pytest.approx(1.0, abs=1e-12)
    assert c["gamma"] == pytest.approx(p["gamma"], abs=1e-12)
    assert c["vega"] == pytest.approx(p["vega"], abs=1e-12)
    assert c["theta"] - p["theta"] == pytest.approx(-r * K * np.exp(-r * T), abs=1e-10)
    assert c["rho"] - p["rho"] == pytest.approx(K * T * np.exp(-r * T), abs=1e-10)


def test_sign_and_range_sanity():
    call = bs_greeks(**BASE, option_type="call")
    put = bs_greeks(**BASE, option_type="put")
    assert 0 < call["delta"] < 1
    assert -1 < put["delta"] < 0
    assert call["gamma"] > 0 and call["vega"] > 0
    assert call["rho"] > 0 > put["rho"]


@pytest.mark.parametrize("bad", [dict(S0=0), dict(K=-1), dict(T=0), dict(sigma=0)])
def test_invalid_inputs_raise(bad):
    with pytest.raises(ValueError):
        bs_greeks(**{**BASE, **bad})
    with pytest.raises(ValueError):
        bs_greeks(**BASE, option_type="straddle")
