"""Discretely monitored Asian options.

Monitoring dates are t_i = i * T / n_steps, i = 1..n_steps. The payoff uses the
average of the prices on those dates: arithmetic average (no closed form, priced
by Monte Carlo) or geometric average (closed form, used as a control variate).
"""
import numpy as np
from scipy.stats import norm

from .estimators import control_variate_adjust, pair_antithetic, summarise
from .paths import simulate_gbm_paths
from .payoffs import payoff
from .validation import validate_inputs


def geometric_asian_price(S0, K, T, r, sigma, n_steps, option_type="call"):
    """Closed-form price of a discretely monitored geometric-average Asian option.

    ln G is normal, with mean ln S0 + (r - sigma^2/2) * T * (n+1) / (2n) and
    variance sigma^2 * T * (n+1)(2n+1) / (6 n^2), so the price is a
    Black-Scholes-type formula on the forward of G.
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")

    n = n_steps
    mean_shift = (r - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    var_G = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    std_G = np.sqrt(var_G)

    forward_G = S0 * np.exp(mean_shift + 0.5 * var_G)
    d1 = (np.log(S0 / K) + mean_shift + var_G) / std_G
    d2 = d1 - std_G
    disc = np.exp(-r * T)

    if option_type == "call":
        return float(disc * (forward_G * norm.cdf(d1) - K * norm.cdf(d2)))
    return float(disc * (K * norm.cdf(-d2) - forward_G * norm.cdf(-d1)))


def asian_price_mc(S0, K, T, r, sigma, n_steps, n_paths, option_type="call",
                   seed=None, antithetic=False, control_variate=False):
    """Monte Carlo price of an arithmetic-average Asian option. Returns (price, standard_error).

    antithetic      : pair each path with its mirror (n_paths must be even).
    control_variate : use the discounted geometric-Asian payoff on the same paths,
                      whose expectation is known in closed form.
    n_paths is always the number of simulated paths (the cost), so methods are
    compared at equal cost; with antithetic=True the standard error is computed
    over the n_paths / 2 independent pairs.
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    paths = simulate_gbm_paths(S0, T, r, sigma, n_steps, n_paths, seed, antithetic)

    disc = np.exp(-r * T)
    arithmetic = paths.mean(axis=1)
    geometric = np.exp(np.log(paths).mean(axis=1))
    Y = disc * payoff(arithmetic, K, option_type)
    C = disc * payoff(geometric, K, option_type)

    if antithetic:
        Y, C = pair_antithetic(Y), pair_antithetic(C)
    if control_variate:
        Y = control_variate_adjust(
            Y, C, geometric_asian_price(S0, K, T, r, sigma, n_steps, option_type)
        )
    return summarise(Y)
