"""Barrier options (zero rebate, no dividends).

barrier_type is one of "down-and-out", "down-and-in", "up-and-out", "up-and-in".
Down barriers need S0 > H, up barriers need S0 < H.

Three prices are provided:
  barrier_price_continuous : Reiner-Rubinstein closed form, continuous monitoring.
  barrier_price_bgk        : closed form with the Broadie-Glasserman-Kou barrier
                             shift, an approximation for discrete monitoring.
  barrier_price_mc         : Monte Carlo with discrete monitoring on n_steps dates.
Continuous monitoring knocks options out more often than discrete monitoring,
which is why the BGK shift moves the barrier away from the spot.
"""
import numpy as np
from scipy.stats import norm

from .black_scholes import black_scholes_price
from .estimators import control_variate_adjust, pair_antithetic, summarise
from .paths import simulate_gbm_paths
from .payoffs import payoff
from .validation import validate_inputs

BARRIER_TYPES = ("down-and-out", "down-and-in", "up-and-out", "up-and-in")
BGK_BETA = 0.5826  # -zeta(1/2) / sqrt(2 * pi)


def _validate_barrier(S0, H, barrier_type):
    if barrier_type not in BARRIER_TYPES:
        raise ValueError(f"barrier_type must be one of {BARRIER_TYPES}, got {barrier_type!r}")
    if H <= 0:
        raise ValueError(f"barrier H must be positive, got {H}")
    if barrier_type.startswith("down") and S0 <= H:
        raise ValueError(f"a down barrier needs S0 > H (S0={S0}, H={H})")
    if barrier_type.startswith("up") and S0 >= H:
        raise ValueError(f"an up barrier needs S0 < H (S0={S0}, H={H})")


def _knock_in_continuous(S, K, H, T, r, sigma, barrier_type, option_type):
    """Reiner-Rubinstein knock-in price (cost of carry b = r, zero rebate)."""
    phi = 1.0 if option_type == "call" else -1.0
    eta = 1.0 if barrier_type.startswith("down") else -1.0
    sqrt_T = np.sqrt(T)
    s_t = sigma * sqrt_T
    mu = (r - 0.5 * sigma**2) / sigma**2
    disc = np.exp(-r * T)
    N = norm.cdf

    x1 = np.log(S / K) / s_t + (1 + mu) * s_t
    x2 = np.log(S / H) / s_t + (1 + mu) * s_t
    y1 = np.log(H**2 / (S * K)) / s_t + (1 + mu) * s_t
    y2 = np.log(H / S) / s_t + (1 + mu) * s_t

    A = phi * S * N(phi * x1) - phi * K * disc * N(phi * x1 - phi * s_t)
    B = phi * S * N(phi * x2) - phi * K * disc * N(phi * x2 - phi * s_t)
    hs2m2 = (H / S) ** (2 * (mu + 1))
    hs2m = (H / S) ** (2 * mu)
    C = phi * S * hs2m2 * N(eta * y1) - phi * K * disc * hs2m * N(eta * y1 - eta * s_t)
    D = phi * S * hs2m2 * N(eta * y2) - phi * K * disc * hs2m * N(eta * y2 - eta * s_t)

    strike_above = K > H
    if barrier_type.startswith("down"):
        if option_type == "call":
            return C if strike_above else A - B + D
        return B - C + D if strike_above else A
    if option_type == "call":
        return A if strike_above else B - C + D
    return A - B + D if strike_above else C


def barrier_price_continuous(S0, K, H, T, r, sigma, barrier_type, option_type="call"):
    """Closed-form price of a continuously monitored barrier option."""
    validate_inputs(S0, K, T, r, sigma, option_type)
    _validate_barrier(S0, H, barrier_type)

    knock_in = _knock_in_continuous(S0, K, H, T, r, sigma, barrier_type, option_type)
    if barrier_type.endswith("-in"):
        return float(knock_in)
    return float(black_scholes_price(S0, K, T, r, sigma, option_type) - knock_in)


def barrier_price_bgk(S0, K, H, T, r, sigma, n_steps, barrier_type, option_type="call"):
    """Discrete-monitoring approximation: continuous price with a shifted barrier.

    Broadie-Glasserman-Kou: H -> H * exp(+/- 0.5826 * sigma * sqrt(dt)), pushed
    away from the spot (up for up barriers, down for down barriers).
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    validate_inputs(S0, K, T, r, sigma, option_type)
    _validate_barrier(S0, H, barrier_type)

    shift = BGK_BETA * sigma * np.sqrt(T / n_steps)
    H_shifted = H * np.exp(shift if barrier_type.startswith("up") else -shift)
    return barrier_price_continuous(S0, K, H_shifted, T, r, sigma, barrier_type, option_type)


def barrier_price_mc(S0, K, H, T, r, sigma, n_steps, n_paths, barrier_type,
                     option_type="call", seed=None, antithetic=False, control_variate=False):
    """Monte Carlo price with discrete monitoring on t_i = i*T/n_steps. Returns (price, standard_error).

    control_variate: uses the discounted vanilla payoff on the same paths
    (expectation = Black-Scholes price), which is strongly correlated with the
    barrier payoff when the barrier is rarely hit.
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    _validate_barrier(S0, H, barrier_type)
    paths = simulate_gbm_paths(S0, T, r, sigma, n_steps, n_paths, seed, antithetic)

    if barrier_type.startswith("down"):
        touched = paths.min(axis=1) <= H
    else:
        touched = paths.max(axis=1) >= H
    alive = touched if barrier_type.endswith("-in") else ~touched

    vanilla = np.exp(-r * T) * payoff(paths[:, -1], K, option_type)
    Y = vanilla * alive

    if antithetic:
        Y, vanilla = pair_antithetic(Y), pair_antithetic(vanilla)
    if control_variate:
        Y = control_variate_adjust(
            Y, vanilla, black_scholes_price(S0, K, T, r, sigma, option_type)
        )
    return summarise(Y)
