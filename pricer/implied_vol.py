"""Implied volatility: invert Black-Scholes for sigma given a market price.

Algorithm: safeguarded Newton-Raphson.
  * Black-Scholes price is strictly increasing in sigma, so the root is unique
    and can be bracketed in [lo, hi]; the bracket shrinks every iteration.
  * Newton steps (using vega) converge quadratically near the root.
  * If vega is tiny (deep in/out of the money, short expiry) or a Newton step
    leaves the bracket, the solver falls back to a bisection step, so it can
    never diverge.
"""
import numpy as np
from scipy.stats import norm

from .black_scholes import black_scholes_price
from .validation import VALID_OPTION_TYPES

SIGMA_FLOOR = 1e-9
SIGMA_CEILING = 1_000.0  # 100,000% volatility: anything above is not a real quote


def price_bounds(S0, K, T, r, option_type):
    """No-arbitrage bounds (lower, upper) for a European option price."""
    discounted_strike = K * np.exp(-r * T)
    if option_type == "call":
        return max(S0 - discounted_strike, 0.0), S0
    return max(discounted_strike - S0, 0.0), discounted_strike


def _validate(price, S0, K, T, r, option_type):
    if S0 <= 0 or K <= 0 or T <= 0:
        raise ValueError("S0, K and T must be positive")
    if option_type not in VALID_OPTION_TYPES:
        raise ValueError("option_type must be 'call' or 'put'")
    if not np.isfinite(price):
        raise ValueError(f"price must be finite, got {price}")
    lower, upper = price_bounds(S0, K, T, r, option_type)
    if price <= lower:
        raise ValueError(
            f"price {price} is at or below the intrinsic/no-arbitrage lower bound "
            f"{lower:.6g}; no positive implied volatility exists"
        )
    if price >= upper:
        raise ValueError(
            f"price {price} is at or above the no-arbitrage upper bound "
            f"{upper:.6g}; no finite implied volatility exists"
        )


def _initial_guess(S0, K, T, r):
    """Manaster-Koehler style starting point, with a sane fallback near the forward."""
    guess = np.sqrt(2.0 * abs(np.log(S0 / K) + r * T) / T)
    return guess if guess > 0.05 else 0.2


def _vega(S0, K, T, r, sigma):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S0 * norm.pdf(d1) * np.sqrt(T)


def implied_volatility(price, S0, K, T, r, option_type="call", tol=1e-12,
                       max_iter=100, use_newton=True, return_iterations=False):
    """Return the Black-Scholes implied volatility of a European option price.

    Raises ValueError if the price violates no-arbitrage bounds or implies a
    volatility outside [1e-9, 1000]. Set use_newton=False for pure bisection
    (slower; useful as a reference). With return_iterations=True the result is
    (sigma, iterations).
    """
    _validate(price, S0, K, T, r, option_type)

    def error(sigma):
        return black_scholes_price(S0, K, T, r, sigma, option_type) - price

    lo, hi = SIGMA_FLOOR, 1.0
    if error(lo) >= 0:
        raise ValueError("price is too close to intrinsic value: implied volatility below 1e-9")
    while error(hi) < 0:
        hi *= 2.0
        if hi > SIGMA_CEILING:
            raise ValueError("implied volatility exceeds 1000 (100,000%)")

    sigma = min(max(_initial_guess(S0, K, T, r), lo), hi)
    for iteration in range(1, max_iter + 1):
        diff = error(sigma)
        if abs(diff) < tol:
            return (sigma, iteration) if return_iterations else sigma

        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        if hi - lo < 1e-15:
            mid = 0.5 * (lo + hi)
            return (mid, iteration) if return_iterations else mid

        candidate = np.nan
        if use_newton:
            vega = _vega(S0, K, T, r, sigma)
            if vega > 1e-12:
                candidate = sigma - diff / vega
        # fall back to bisection if Newton is unusable or leaves the bracket
        sigma = candidate if lo < candidate < hi else 0.5 * (lo + hi)

    raise RuntimeError(f"implied volatility did not converge in {max_iter} iterations")
