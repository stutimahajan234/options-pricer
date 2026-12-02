import itertools

import numpy as np
import pytest

from pricer import black_scholes_price

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)


def test_known_values():
    assert black_scholes_price(**BASE, option_type="call") == pytest.approx(10.4506, abs=1e-4)
    assert black_scholes_price(**BASE, option_type="put") == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize(
    "S0, K, T, r, sigma",
    list(itertools.product([80, 100, 130], [90, 100, 120], [0.25, 1, 3], [0.0, 0.05], [0.1, 0.4])),
)
def test_put_call_parity(S0, K, T, r, sigma):
    call = black_scholes_price(S0, K, T, r, sigma, "call")
    put = black_scholes_price(S0, K, T, r, sigma, "put")
    assert call - put == pytest.approx(S0 - K * np.exp(-r * T), abs=1e-9)


def test_price_increases_with_volatility():
    prices = [black_scholes_price(100, 100, 1, 0.05, s, "call") for s in (0.1, 0.2, 0.4)]
    assert prices == sorted(prices)


def test_call_respects_no_arbitrage_bounds():
    S0, K, T, r, sigma = 100, 90, 1, 0.05, 0.2
    call = black_scholes_price(S0, K, T, r, sigma, "call")
    assert max(S0 - K * np.exp(-r * T), 0) <= call <= S0


@pytest.mark.parametrize(
    "bad",
    [dict(S0=0), dict(S0=-1), dict(K=0), dict(T=0), dict(T=-1), dict(sigma=0), dict(sigma=-0.2)],
)
def test_invalid_numeric_inputs_raise(bad):
    with pytest.raises(ValueError):
        black_scholes_price(**{**BASE, **bad})


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        black_scholes_price(**BASE, option_type="straddle")


def test_zero_dividend_yield_is_the_default():
    for option_type in ("call", "put"):
        assert black_scholes_price(**BASE, option_type=option_type, q=0.0) == black_scholes_price(
            **BASE, option_type=option_type
        )


@pytest.mark.parametrize("q", [0.01, 0.04, 0.1])
def test_put_call_parity_with_dividend_yield(q):
    call = black_scholes_price(**BASE, option_type="call", q=q)
    put = black_scholes_price(**BASE, option_type="put", q=q)
    parity = BASE["S0"] * np.exp(-q * BASE["T"]) - BASE["K"] * np.exp(-BASE["r"] * BASE["T"])
    assert call - put == pytest.approx(parity, abs=1e-10)


def test_dividend_yield_lowers_calls_and_raises_puts():
    call = [black_scholes_price(**BASE, option_type="call", q=q) for q in (0.0, 0.03, 0.08)]
    put = [black_scholes_price(**BASE, option_type="put", q=q) for q in (0.0, 0.03, 0.08)]
    assert call == sorted(call, reverse=True)
    assert put == sorted(put)
