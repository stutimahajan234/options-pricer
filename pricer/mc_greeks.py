"""Monte Carlo Greeks with three estimators.

pathwise : differentiate the payoff path by path       -> delta, vega, rho
lr       : likelihood ratio (score function) weights   -> delta, gamma, vega
fd       : central finite differences, common random numbers
                                                       -> delta, gamma, vega, rho, theta

Every estimator is an average of per-path samples, so each Greek comes with a
standard error. Units match pricer.greeks (see that module's docstring).

Why three? Pathwise is unbiased and low-variance but needs a differentiable
payoff (it cannot give gamma for a vanilla option: the payoff kink makes the
second derivative a delta function). The likelihood ratio method needs no
payoff smoothness and handles gamma, at the cost of higher variance. Finite
differences work for anything but carry a bump-size bias/variance trade-off.
"""
import numpy as np

from .payoffs import payoff
from .validation import validate_inputs

SUPPORTED = {
    "pathwise": ("delta", "vega", "rho"),
    "lr": ("delta", "gamma", "vega"),
    "fd": ("delta", "gamma", "vega", "rho", "theta"),
}


def _terminal(S0, T, r, sigma, Z):
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)


def _disc_payoff(S0, K, T, r, sigma, Z, option_type):
    return np.exp(-r * T) * payoff(_terminal(S0, T, r, sigma, Z), K, option_type)


def _summarise(samples):
    n = len(samples)
    return float(np.mean(samples)), float(np.std(samples, ddof=1) / np.sqrt(n))


def _pathwise(S0, K, T, r, sigma, Z, option_type):
    sqrt_T = np.sqrt(T)
    disc = np.exp(-r * T)
    S_T = _terminal(S0, T, r, sigma, Z)
    sign = 1.0 if option_type == "call" else -1.0
    in_the_money = (S_T > K) if option_type == "call" else (S_T < K)
    live = sign * in_the_money * disc

    delta = live * S_T / S0
    vega = live * S_T * (sqrt_T * Z - sigma * T)
    rho = -T * disc * payoff(S_T, K, option_type) + live * S_T * T
    return {"delta": delta, "vega": vega, "rho": rho}


def _likelihood_ratio(S0, K, T, r, sigma, Z, option_type):
    sqrt_T = np.sqrt(T)
    f = _disc_payoff(S0, K, T, r, sigma, Z, option_type)

    delta = f * Z / (S0 * sigma * sqrt_T)
    gamma = f * ((Z**2 - 1.0) / (S0**2 * sigma**2 * T) - Z / (S0**2 * sigma * sqrt_T))
    vega = f * ((Z**2 - 1.0) / sigma - Z * sqrt_T)
    return {"delta": delta, "gamma": gamma, "vega": vega}


def _finite_difference(S0, K, T, r, sigma, Z, option_type, bump, rate_bump):
    def f(S0_=S0, T_=T, r_=r, sigma_=sigma):
        return _disc_payoff(S0_, K, T_, r_, sigma_, Z, option_type)

    f0 = f()
    h_s, h_sig, h_t = bump * S0, bump * sigma, bump * T

    delta = (f(S0_=S0 + h_s) - f(S0_=S0 - h_s)) / (2 * h_s)
    gamma = (f(S0_=S0 + h_s) - 2 * f0 + f(S0_=S0 - h_s)) / h_s**2
    vega = (f(sigma_=sigma + h_sig) - f(sigma_=sigma - h_sig)) / (2 * h_sig)
    rho = (f(r_=r + rate_bump) - f(r_=r - rate_bump)) / (2 * rate_bump)
    theta = -(f(T_=T + h_t) - f(T_=T - h_t)) / (2 * h_t)
    return {"delta": delta, "gamma": gamma, "vega": vega, "rho": rho, "theta": theta}


def monte_carlo_greeks(S0, K, T, r, sigma, n_sims, option_type="call",
                       method="pathwise", seed=None, bump=0.01, rate_bump=1e-4):
    """Estimate Greeks by Monte Carlo.

    Returns {greek: (estimate, standard_error)} for the Greeks the chosen
    method supports (see SUPPORTED). For method="fd", `bump` is the relative
    bump for S0, sigma and T and `rate_bump` is the absolute bump for r; all
    bumped prices reuse the same random numbers (common random numbers).
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    if method not in SUPPORTED:
        raise ValueError(f"method must be one of {sorted(SUPPORTED)}, got {method!r}")
    if n_sims < 2:
        raise ValueError(f"n_sims must be at least 2, got {n_sims}")

    Z = np.random.default_rng(seed).standard_normal(n_sims)

    if method == "pathwise":
        samples = _pathwise(S0, K, T, r, sigma, Z, option_type)
    elif method == "lr":
        samples = _likelihood_ratio(S0, K, T, r, sigma, Z, option_type)
    else:
        samples = _finite_difference(S0, K, T, r, sigma, Z, option_type, bump, rate_bump)

    return {greek: _summarise(s) for greek, s in samples.items()}
