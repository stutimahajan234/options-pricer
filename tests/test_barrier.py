import itertools

import numpy as np
import pytest

from pricer import (
    barrier_price_bgk,
    barrier_price_continuous,
    barrier_price_mc,
    black_scholes_price,
    simulate_gbm_paths,
)
from pricer.barrier import BARRIER_TYPES

BASE = dict(S0=100, T=1, r=0.05, sigma=0.2)
STRIKE_BARRIER_PAIRS = [(100, 85), (100, 120), (90, 95), (110, 105), (95, 130), (80, 90)]


def _valid_cases():
    for barrier_type, option_type, (K, H) in itertools.product(
        BARRIER_TYPES, ("call", "put"), STRIKE_BARRIER_PAIRS
    ):
        if barrier_type.startswith("down") and not BASE["S0"] > H:
            continue
        if barrier_type.startswith("up") and not BASE["S0"] < H:
            continue
        yield barrier_type, option_type, K, H


CASES = list(_valid_cases())


def test_case_grid_covers_every_type_and_both_strike_sides():
    assert len(CASES) >= 20
    assert {c[0] for c in CASES} == set(BARRIER_TYPES)
    for barrier_type in BARRIER_TYPES:
        for option_type in ("call", "put"):
            strikes_vs_barrier = {K > H for bt, ot, K, H in CASES if bt == barrier_type and ot == option_type}
            assert strikes_vs_barrier == {True, False}


@pytest.mark.parametrize("barrier_type, option_type, K, H", CASES)
def test_discrete_monte_carlo_matches_bgk_closed_form(barrier_type, option_type, K, H):
    n_steps = 100
    price, se = barrier_price_mc(
        **BASE, K=K, H=H, n_steps=n_steps, n_paths=30_000, barrier_type=barrier_type,
        option_type=option_type, seed=1, antithetic=True, control_variate=True,
    )
    bgk = barrier_price_bgk(**BASE, K=K, H=H, n_steps=n_steps, barrier_type=barrier_type,
                            option_type=option_type)
    # BGK is an O(dt) approximation, so allow a small absolute slack on top of sampling error
    assert abs(price - bgk) < 4 * se + 0.01


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("direction, H, K", [("down", 85, 100), ("up", 120, 100), ("down", 95, 90)])
def test_in_plus_out_equals_vanilla(option_type, direction, H, K):
    vanilla = black_scholes_price(**BASE, K=K, option_type=option_type)
    cont_in = barrier_price_continuous(**BASE, K=K, H=H, barrier_type=f"{direction}-and-in", option_type=option_type)
    cont_out = barrier_price_continuous(**BASE, K=K, H=H, barrier_type=f"{direction}-and-out", option_type=option_type)
    bgk_in = barrier_price_bgk(**BASE, K=K, H=H, n_steps=52, barrier_type=f"{direction}-and-in", option_type=option_type)
    bgk_out = barrier_price_bgk(**BASE, K=K, H=H, n_steps=52, barrier_type=f"{direction}-and-out", option_type=option_type)
    assert cont_in + cont_out == pytest.approx(vanilla, abs=1e-10)
    assert bgk_in + bgk_out == pytest.approx(vanilla, abs=1e-10)


def test_monte_carlo_in_plus_out_equals_vanilla_path_by_path():
    kwargs = dict(**BASE, K=100, H=90, n_steps=40, n_paths=20_000, option_type="call", seed=13)
    knock_in, _ = barrier_price_mc(**kwargs, barrier_type="down-and-in")
    knock_out, _ = barrier_price_mc(**kwargs, barrier_type="down-and-out")
    paths = simulate_gbm_paths(BASE["S0"], BASE["T"], BASE["r"], BASE["sigma"], 40, 20_000, seed=13)
    vanilla = np.exp(-BASE["r"] * BASE["T"]) * np.maximum(paths[:, -1] - 100, 0).mean()
    assert knock_in + knock_out == pytest.approx(vanilla, abs=1e-10)


def test_discrete_monitoring_is_closer_to_bgk_than_to_continuous():
    """Continuous monitoring knocks out more often; BGK must capture that gap."""
    kwargs = dict(**BASE, K=90, H=95, barrier_type="down-and-out", option_type="call")
    n_steps = 50
    mc, se = barrier_price_mc(**kwargs, n_steps=n_steps, n_paths=60_000, seed=8,
                              antithetic=True, control_variate=True)
    bgk = barrier_price_bgk(**kwargs, n_steps=n_steps)
    continuous = barrier_price_continuous(**kwargs)
    assert continuous < bgk                       # knock-out is cheaper under continuous monitoring
    assert abs(mc - bgk) < abs(mc - continuous) / 5


def test_bgk_converges_to_continuous_as_monitoring_gets_finer():
    kwargs = dict(**BASE, K=100, H=90, barrier_type="down-and-out", option_type="call")
    continuous = barrier_price_continuous(**kwargs)
    gaps = [abs(barrier_price_bgk(**kwargs, n_steps=n) - continuous) for n in (10, 100, 10_000, 10**8)]
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[-1] < 1e-3


def test_knock_out_cheaper_and_knock_in_dearer_under_continuous_monitoring():
    for barrier_type in ("down-and-out", "up-and-out"):
        H = 85 if barrier_type.startswith("down") else 120
        kw = dict(**BASE, K=100, H=H, barrier_type=barrier_type, option_type="call")
        assert barrier_price_continuous(**kw) <= barrier_price_bgk(**kw, n_steps=52)
    for barrier_type in ("down-and-in", "up-and-in"):
        H = 85 if barrier_type.startswith("down") else 120
        kw = dict(**BASE, K=100, H=H, barrier_type=barrier_type, option_type="call")
        assert barrier_price_continuous(**kw) >= barrier_price_bgk(**kw, n_steps=52)


def test_distant_barrier_recovers_vanilla():
    vanilla = black_scholes_price(**BASE, K=100, option_type="call")
    far_down = barrier_price_continuous(**BASE, K=100, H=1.0, barrier_type="down-and-out")
    far_up = barrier_price_continuous(**BASE, K=100, H=1e6, barrier_type="up-and-out")
    assert far_down == pytest.approx(vanilla, abs=1e-8)
    assert far_up == pytest.approx(vanilla, abs=1e-8)


def test_barrier_at_the_spot_knocks_out_almost_everything():
    price = barrier_price_continuous(**BASE, K=100, H=99.9999999, barrier_type="down-and-out")
    assert 0 <= price < 1e-3


def test_down_and_out_call_rises_as_barrier_moves_away():
    prices = [
        barrier_price_continuous(**BASE, K=100, H=H, barrier_type="down-and-out")
        for H in (98, 92, 85, 75, 60)
    ]
    assert prices == sorted(prices)


def test_control_variate_reduces_standard_error_for_a_rarely_hit_barrier():
    kwargs = dict(**BASE, K=100, H=70, n_steps=50, n_paths=40_000, barrier_type="down-and-out", seed=3)
    _, se_plain = barrier_price_mc(**kwargs)
    _, se_cv = barrier_price_mc(**kwargs, control_variate=True)
    assert se_cv < se_plain / 5


def test_seed_reproducibility():
    kwargs = dict(**BASE, K=100, H=90, n_steps=20, n_paths=2000, barrier_type="down-and-out",
                  seed=6, antithetic=True, control_variate=True)
    assert barrier_price_mc(**kwargs) == barrier_price_mc(**kwargs)


@pytest.mark.parametrize(
    "bad",
    [
        dict(barrier_type="down-and-out", H=100),   # barrier at spot
        dict(barrier_type="down-and-out", H=110),   # down barrier above spot
        dict(barrier_type="up-and-out", H=90),      # up barrier below spot
        dict(barrier_type="down-and-out", H=0),
        dict(barrier_type="sideways-and-out", H=90),
    ],
)
def test_invalid_barrier_setups_raise(bad):
    with pytest.raises(ValueError):
        barrier_price_continuous(**BASE, K=100, **bad)
    with pytest.raises(ValueError):
        barrier_price_mc(**BASE, K=100, n_steps=5, n_paths=100, **bad)


def test_other_invalid_inputs_raise():
    with pytest.raises(ValueError):
        barrier_price_bgk(**BASE, K=100, H=90, n_steps=0, barrier_type="down-and-out")
    with pytest.raises(ValueError):
        barrier_price_continuous(**{**BASE, "sigma": 0}, K=100, H=90, barrier_type="down-and-out")
    with pytest.raises(ValueError):
        barrier_price_continuous(**BASE, K=100, H=90, barrier_type="down-and-out", option_type="straddle")
