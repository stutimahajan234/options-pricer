"""Analytical Black-Scholes Greeks.

Units (raw partial derivatives, no rescaling):
    delta : dV/dS
    gamma : d2V/dS2
    vega  : dV/dsigma   (per 1.00 change in volatility, i.e. 100 vol points)
    theta : -dV/dT      (per year; divide by 365 for per-day decay)
    rho   : dV/dr       (per 1.00 change in rate)
"""
import numpy as np
from scipy.stats import norm

from .validation import validate_inputs


def bs_greeks(S0, K, T, r, sigma, option_type="call"):
    """Return dict with delta, gamma, vega, theta, rho for a European option."""
    validate_inputs(S0, K, T, r, sigma, option_type)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    pdf_d1 = norm.pdf(d1)
    disc = np.exp(-r * T)

    gamma = pdf_d1 / (S0 * sigma * sqrt_T)
    vega = S0 * pdf_d1 * sqrt_T
    decay = -S0 * pdf_d1 * sigma / (2 * sqrt_T)

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = decay - r * K * disc * norm.cdf(d2)
        rho = K * T * disc * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        theta = decay + r * K * disc * norm.cdf(-d2)
        rho = -K * T * disc * norm.cdf(-d2)

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }
