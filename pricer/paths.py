"""Multi-step geometric Brownian motion paths under the risk-neutral measure."""
import numpy as np


def simulate_gbm_paths(S0, T, r, sigma, n_steps, n_paths, seed=None, antithetic=False, q=0.0):
    """Simulate GBM paths with exact log-steps on an equally spaced grid.

    Returns an array of shape (n_paths, n_steps) holding the price at the
    monitoring dates t_i = i * T / n_steps for i = 1..n_steps (S0 itself is not
    included). With antithetic=True the second half of the rows reuses the
    negated normals of the first half, so n_paths must be even and row i pairs
    with row i + n_paths // 2.

    q is a continuous dividend yield (drift becomes r - q - sigma^2 / 2).

    Memory use is n_paths * n_steps floats.
    """
    if S0 <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S0, T and sigma must be positive")
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    if n_paths < 2:
        raise ValueError(f"n_paths must be at least 2, got {n_paths}")
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    if antithetic:
        Z_half = rng.standard_normal((n_paths // 2, n_steps))
        Z = np.concatenate([Z_half, -Z_half], axis=0)
    else:
        Z = rng.standard_normal((n_paths, n_steps))

    log_steps = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    return S0 * np.exp(np.cumsum(log_steps, axis=1))
