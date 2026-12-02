"""Variance-reduction analysis across products and methods.

Compares plain Monte Carlo, antithetic variates, a control variate and both
combined on three products (European call, arithmetic Asian call, barrier
call) at equal numbers of simulated paths, reporting for each:
  * standard error
  * variance reduction factor  = (SE_plain / SE_method)^2
  * wall-clock time (best of several repeats)
  * work-normalised efficiency = (var_plain * time_plain) / (var_method * time_method)
    i.e. how much more precision per second, so extra cost per path is counted
  * paths a method would need to reach a target standard error
"""
import time

import numpy as np

from .asian import asian_price_mc
from .barrier import barrier_price_mc
from .monte_carlo import (
    monte_carlo_price,
    monte_carlo_price_antithetic,
    monte_carlo_price_antithetic_control_variate,
    monte_carlo_price_control_variate,
)

METHODS = ("plain", "antithetic", "control_variate", "both")
_FLAGS = {
    "plain": (False, False),
    "antithetic": (True, False),
    "control_variate": (False, True),
    "both": (True, True),
}


def standard_products(S0=100, K=100, T=1, r=0.05, sigma=0.2, asian_steps=50,
                      barrier=90, barrier_steps=52):
    """Runners {product: run(method, n_paths, seed) -> (price, standard_error)}."""

    def european(method, n_paths, seed):
        fn = {
            "plain": monte_carlo_price,
            "antithetic": monte_carlo_price_antithetic,
            "control_variate": monte_carlo_price_control_variate,
            "both": monte_carlo_price_antithetic_control_variate,
        }[method]
        return fn(S0, K, T, r, sigma, n_paths, "call", seed)

    def asian(method, n_paths, seed):
        anti, cv = _FLAGS[method]
        return asian_price_mc(S0, K, T, r, sigma, asian_steps, n_paths, "call",
                              seed=seed, antithetic=anti, control_variate=cv)

    def barrier_option(method, n_paths, seed):
        anti, cv = _FLAGS[method]
        return barrier_price_mc(S0, K, barrier, T, r, sigma, barrier_steps, n_paths,
                                "down-and-out", "call", seed=seed,
                                antithetic=anti, control_variate=cv)

    return {
        "European call": european,
        f"Asian call ({asian_steps} dates)": asian,
        f"Down-and-out call (H={barrier})": barrier_option,
    }


def _timed(run, method, n_paths, seed, repeats):
    best = float("inf")
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = run(method, n_paths, seed)
        best = min(best, time.perf_counter() - start)
    return result, best


def variance_study(products, n_paths=100_000, seed=42, repeats=3, target_se=0.01):
    """Compare all four methods on every product. Returns a list of row dicts."""
    if n_paths < 4 or n_paths % 2:
        raise ValueError("n_paths must be an even number of at least 4")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if target_se <= 0:
        raise ValueError("target_se must be positive")

    rows = []
    for name, run in products.items():
        measured = {m: _timed(run, m, n_paths, seed, repeats) for m in METHODS}
        (_, se_plain), t_plain = measured["plain"]
        for method in METHODS:
            (price, se), seconds = measured[method]
            rows.append({
                "product": name,
                "method": method,
                "price": float(price),
                "se": float(se),
                "variance_reduction": float((se_plain / se) ** 2),
                "seconds": seconds,
                "efficiency": float((se_plain**2 * t_plain) / (se**2 * seconds)),
                "paths_for_target_se": int(np.ceil(n_paths * (se / target_se) ** 2)),
            })
    return rows


def convergence_study(run, sizes, seed=42, methods=METHODS):
    """Standard error against number of paths: {method: [se for each size]}."""
    if any(n < 4 or n % 2 for n in sizes):
        raise ValueError("every size must be an even number of at least 4")
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}; choose from {METHODS}")
    return {m: [float(run(m, n, seed)[1]) for n in sizes] for m in methods}


def fit_loglog_slope(sizes, standard_errors):
    """Slope of log(SE) against log(n); plain Monte Carlo theory says -0.5."""
    return float(np.polyfit(np.log(sizes), np.log(standard_errors), 1)[0])
