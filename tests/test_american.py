import numpy as np
import pytest

from pricer import binomial_price, black_scholes_price, lsm_american_price

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
LS = dict(K=40, r=0.06)  # Longstaff-Schwartz (2001) benchmark put contract


# ----------------------------------------------------------------- binomial tree
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("params", [BASE, dict(S0=90, K=100, T=0.5, r=0.03, sigma=0.3),
                                    dict(S0=100, K=100, T=1, r=0.05, sigma=0.2, q=0.04)])
def test_european_tree_converges_to_black_scholes(option_type, params):
    tree = binomial_price(**params, n_steps=2000, option_type=option_type, american=False)
    assert tree == pytest.approx(black_scholes_price(**params, option_type=option_type), abs=3e-3)


def test_american_call_without_dividends_equals_european():
    american = binomial_price(**BASE, n_steps=1000, option_type="call", american=True)
    european = binomial_price(**BASE, n_steps=1000, option_type="call", american=False)
    assert american == pytest.approx(european, abs=1e-9)


def test_american_call_with_dividends_carries_an_early_exercise_premium():
    q = 0.08
    american = binomial_price(**BASE, n_steps=1000, option_type="call", q=q)
    european = binomial_price(**BASE, n_steps=1000, option_type="call", q=q, american=False)
    assert american - european > 0.3
    assert american <= BASE["S0"]


def test_american_put_carries_an_early_exercise_premium():
    american = binomial_price(**BASE, n_steps=1000, option_type="put")
    european = black_scholes_price(**BASE, option_type="put")
    assert american - european > 0.4


def test_deep_in_the_money_put_is_exercised_immediately():
    price = binomial_price(S0=50, K=100, T=1, r=0.05, sigma=0.2, n_steps=500, option_type="put")
    assert price == pytest.approx(50.0, abs=1e-9)


def test_american_put_monotonicity():
    def put(**kw):
        return binomial_price(**{**BASE, **kw}, n_steps=500, option_type="put")

    assert put(sigma=0.15) < put(sigma=0.25) < put(sigma=0.4)
    assert put(S0=90) > put(S0=100) > put(S0=110)
    assert put(K=90) < put(K=100) < put(K=110)


def test_european_le_bermudan_le_american():
    kwargs = dict(**BASE, n_steps=1200, option_type="put")
    european = binomial_price(**kwargs, american=False)
    bermudan = binomial_price(**kwargs, exercise_every=24)
    american = binomial_price(**kwargs)
    assert european < bermudan < american


@pytest.mark.parametrize(
    "S0, sigma, T, published",
    [(36, 0.2, 1, 4.478), (38, 0.2, 1, 3.250), (40, 0.2, 1, 2.314),
     (44, 0.2, 1, 1.110), (36, 0.4, 1, 7.101)],
)
def test_matches_published_longstaff_schwartz_benchmark(S0, sigma, T, published):
    """50 exercise dates per year, as in the Longstaff-Schwartz (2001) put table."""
    price = binomial_price(S0=S0, T=T, sigma=sigma, **LS, n_steps=3000,
                           option_type="put", exercise_every=60)
    assert price == pytest.approx(published, abs=2e-3)


def test_tree_converges_as_steps_increase():
    kwargs = dict(S0=36, K=40, T=1, r=0.06, sigma=0.2, option_type="put")
    assert binomial_price(**kwargs, n_steps=2000) == pytest.approx(
        binomial_price(**kwargs, n_steps=8000), abs=5e-4
    )


@pytest.mark.parametrize(
    "kwargs",
    [dict(n_steps=0), dict(exercise_every=0), dict(exercise_every=1.5), dict(sigma=-0.2),
     dict(option_type="straddle"), dict(n_steps=2, r=0.5, sigma=0.01)],
)
def test_binomial_invalid_inputs_raise(kwargs):
    args = {**BASE, "n_steps": 100, **kwargs}
    with pytest.raises(ValueError):
        binomial_price(**args)


# ------------------------------------------------------------ Longstaff-Schwartz
LSM_CASES = [
    (dict(S0=36, sigma=0.2, T=1, **LS), "put", 0.0),
    (dict(S0=40, sigma=0.2, T=1, **LS), "put", 0.0),
    (dict(S0=36, sigma=0.4, T=1, **LS), "put", 0.0),
    (dict(**BASE), "put", 0.0),
    (dict(**BASE), "call", 0.08),
]


@pytest.mark.parametrize("params, option_type, q", LSM_CASES)
@pytest.mark.parametrize("flags", [dict(), dict(control_variate=True),
                                   dict(antithetic=True, control_variate=True)])
def test_lsm_matches_bermudan_tree_on_the_same_exercise_dates(params, option_type, q, flags):
    reference = binomial_price(**params, n_steps=3000, option_type=option_type, q=q,
                               exercise_every=60)
    price, se = lsm_american_price(**params, n_steps=50, n_paths=100_000,
                                   option_type=option_type, q=q, seed=1, **flags)
    # LSM is slightly low-biased (approximate exercise policy), so allow a small slack
    assert abs(price - reference) < 4 * se + 0.02


def test_lsm_captures_the_early_exercise_premium():
    price, se = lsm_american_price(**BASE, n_steps=50, n_paths=100_000, option_type="put",
                                   seed=2, control_variate=True)
    assert price - 4 * se > black_scholes_price(**BASE, option_type="put") + 0.3


def test_lsm_call_without_dividends_matches_european():
    price, se = lsm_american_price(**BASE, n_steps=50, n_paths=100_000, option_type="call",
                                   seed=3, control_variate=True)
    assert abs(price - black_scholes_price(**BASE, option_type="call")) < 4 * se + 0.02


def test_control_variate_reduces_the_standard_error():
    kwargs = dict(**BASE, n_steps=50, n_paths=100_000, option_type="put", seed=4)
    _, se_plain = lsm_american_price(**kwargs)
    _, se_cv = lsm_american_price(**kwargs, control_variate=True)
    assert se_cv < 0.8 * se_plain


def test_richer_regression_basis_finds_more_value():
    kwargs = dict(**BASE, n_steps=50, n_paths=100_000, option_type="put", seed=5,
                  control_variate=True)
    linear, _ = lsm_american_price(**kwargs, degree=1)
    cubic, _ = lsm_american_price(**kwargs, degree=3)
    assert cubic > linear + 0.02


def test_lsm_is_floored_at_immediate_exercise():
    price, _ = lsm_american_price(S0=50, K=100, T=1, r=0.05, sigma=0.2, n_steps=20,
                                  n_paths=20_000, option_type="put", seed=6)
    assert price >= 50.0


def test_single_exercise_date_reduces_to_european():
    price, se = lsm_american_price(**BASE, n_steps=1, n_paths=200_000, option_type="put", seed=7)
    assert abs(price - black_scholes_price(**BASE, option_type="put")) < 4 * se


def test_reported_standard_error_matches_empirical_spread():
    prices, ses = [], []
    for seed in range(200):
        p, se = lsm_american_price(**BASE, n_steps=12, n_paths=3_000, option_type="put",
                                   seed=seed, control_variate=True)
        prices.append(p)
        ses.append(se)
    assert np.mean(ses) == pytest.approx(np.std(prices, ddof=1), rel=0.15)


def test_lsm_reproducible_with_seed():
    kwargs = dict(**BASE, n_steps=10, n_paths=2000, option_type="put", seed=8,
                  antithetic=True, control_variate=True)
    assert lsm_american_price(**kwargs) == lsm_american_price(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [dict(degree=0), dict(degree=2.5), dict(n_steps=0), dict(option_type="straddle"),
     dict(sigma=0), dict(n_paths=11, antithetic=True)],
)
def test_lsm_invalid_inputs_raise(kwargs):
    args = {**BASE, "n_steps": 10, "n_paths": 1000, "option_type": "put", **kwargs}
    with pytest.raises(ValueError):
        lsm_american_price(**args)
