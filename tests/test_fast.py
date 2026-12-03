import math

import numpy as np
import pytest
from scipy import stats

numba = pytest.importorskip("numba")

from pricer import asian_price_mc, barrier_price_bgk, barrier_price_mc  # noqa: E402
from pricer.fast import (  # noqa: E402
    asian_price_fast,
    barrier_price_fast,
    normal_samples,
)

BASE = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
VARIANTS = [dict(), dict(antithetic=True), dict(control_variate=True),
            dict(antithetic=True, control_variate=True)]


# ------------------------------------------------------- random number generator
@pytest.fixture(scope="module")
def normals():
    return normal_samples(100_000, 20, seed=5)


def test_normals_are_finite_with_the_right_moments(normals):
    flat = normals.ravel()
    assert np.all(np.isfinite(flat))
    assert abs(flat.mean()) < 4 / math.sqrt(flat.size)
    assert flat.var() == pytest.approx(1.0, rel=0.01)
    assert abs(stats.skew(flat)) < 0.02
    assert abs(stats.kurtosis(flat)) < 0.05          # excess kurtosis of a normal is 0


def test_normals_pass_a_kolmogorov_smirnov_test(normals):
    sample = normals.ravel()[:200_000]
    assert stats.kstest(sample, "norm").pvalue > 1e-3


def test_normals_have_correct_tail_mass(normals):
    flat = normals.ravel()
    expected = 2 * stats.norm.sf(3)
    assert np.mean(np.abs(flat) > 3) == pytest.approx(expected, rel=0.1)


def test_normals_are_uncorrelated_within_and_across_streams(normals):
    def corr(a, b):
        return abs(np.corrcoef(a, b)[0, 1])

    assert corr(normals[:, 0], normals[:, 1]) < 0.01          # successive steps of one path
    assert corr(normals[:, 0], normals[:, 2]) < 0.01
    assert corr(normals[:-1, 0], normals[1:, 0]) < 0.01       # neighbouring samples i, i+1
    assert corr(normals[:, 3], normal_samples(100_000, 20, seed=6)[:, 3]) < 0.01  # adjacent seeds


def test_normals_are_reproducible_and_seed_dependent():
    a = normal_samples(1000, 10, seed=1)
    assert np.array_equal(a, normal_samples(1000, 10, seed=1))
    assert not np.array_equal(a, normal_samples(1000, 10, seed=2))


# ----------------------------------------------------------- reproducibility
@pytest.mark.parametrize("flags", VARIANTS)
def test_asian_is_reproducible(flags):
    kwargs = dict(**BASE, n_steps=20, n_paths=4_000, seed=4, **flags)
    assert asian_price_fast(**kwargs) == asian_price_fast(**kwargs)


def test_results_do_not_depend_on_thread_count():
    kwargs = dict(**BASE, n_steps=30, n_paths=20_000, seed=9, antithetic=True, control_variate=True)
    barrier_kwargs = dict(**BASE, H=90, n_steps=30, n_paths=20_000, barrier_type="down-and-out",
                          seed=9, control_variate=True)
    original = numba.get_num_threads()
    try:
        results = []
        for threads in (1, 2, original):
            numba.set_num_threads(threads)
            results.append((asian_price_fast(**kwargs), barrier_price_fast(**barrier_kwargs)))
    finally:
        numba.set_num_threads(original)
    assert original >= 2
    assert all(r == results[0] for r in results)


# --------------------------------------- statistical agreement with NumPy versions
@pytest.mark.parametrize("flags", VARIANTS)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_asian_agrees_with_numpy_implementation(flags, option_type):
    kwargs = dict(**BASE, n_steps=50, n_paths=200_000, option_type=option_type, **flags)
    fast, se_fast = asian_price_fast(**kwargs, seed=1)
    ref, se_ref = asian_price_mc(**kwargs, seed=2)
    assert abs(fast - ref) < 4 * math.hypot(se_fast, se_ref)
    assert se_fast / se_ref == pytest.approx(1.0, rel=0.08)   # same variance-reduction behaviour


BARRIER_CASES = [
    ("down-and-out", "call", 100, 90), ("down-and-in", "put", 100, 85),
    ("up-and-out", "put", 110, 120), ("up-and-in", "call", 95, 115),
    ("down-and-out", "put", 90, 95), ("up-and-out", "call", 100, 130),
]


@pytest.mark.parametrize("barrier_type, option_type, K, H", BARRIER_CASES)
@pytest.mark.parametrize("antithetic", [False, True])
def test_barrier_agrees_with_numpy_implementation_and_bgk(barrier_type, option_type, K, H, antithetic):
    params = {**BASE, "K": K}
    kwargs = dict(**params, H=H, n_steps=52, n_paths=100_000, barrier_type=barrier_type,
                  option_type=option_type, antithetic=antithetic, control_variate=True)
    fast, se_fast = barrier_price_fast(**kwargs, seed=1)
    ref, se_ref = barrier_price_mc(**kwargs, seed=2)
    assert abs(fast - ref) < 4 * math.hypot(se_fast, se_ref) + 1e-9
    bgk = barrier_price_bgk(**params, H=H, n_steps=52, barrier_type=barrier_type,
                            option_type=option_type)
    assert abs(fast - bgk) < 4 * se_fast + 0.02


def test_knock_in_plus_knock_out_equals_vanilla_on_the_same_paths():
    kwargs = dict(**BASE, n_steps=40, n_paths=50_000, option_type="call", seed=13)
    knock_in, _ = barrier_price_fast(**kwargs, H=90, barrier_type="down-and-in")
    knock_out, _ = barrier_price_fast(**kwargs, H=90, barrier_type="down-and-out")
    vanilla, _ = barrier_price_fast(**kwargs, H=1e-9, barrier_type="down-and-out")
    assert knock_in + knock_out == pytest.approx(vanilla, abs=1e-10)


def test_reported_standard_error_matches_empirical_spread():
    prices, ses = [], []
    for seed in range(200):
        p, se = asian_price_fast(**BASE, n_steps=12, n_paths=2_000, seed=seed, control_variate=True)
        prices.append(p)
        ses.append(se)
    assert np.mean(ses) == pytest.approx(np.std(prices, ddof=1), rel=0.15)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "kwargs",
    [dict(sigma=-0.1), dict(n_steps=0), dict(n_paths=1), dict(n_paths=11, antithetic=True),
     dict(option_type="straddle")],
)
def test_asian_invalid_inputs_raise(kwargs):
    args = {**BASE, "n_steps": 10, "n_paths": 100, **kwargs}
    with pytest.raises(ValueError):
        asian_price_fast(**args)


@pytest.mark.parametrize(
    "kwargs",
    [dict(H=100), dict(H=110), dict(barrier_type="up-and-out", H=90), dict(H=0),
     dict(barrier_type="sideways-and-out"), dict(n_steps=0), dict(n_paths=11, antithetic=True)],
)
def test_barrier_invalid_inputs_raise(kwargs):
    args = {**BASE, "H": 90, "n_steps": 10, "n_paths": 100, "barrier_type": "down-and-out", **kwargs}
    with pytest.raises(ValueError):
        barrier_price_fast(**args)
