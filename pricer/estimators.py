"""Small shared helpers for Monte Carlo estimators."""
import numpy as np


def summarise(samples):
    """Mean and standard error of i.i.d. samples."""
    n = len(samples)
    return float(np.mean(samples)), float(np.std(samples, ddof=1) / np.sqrt(n))


def pair_antithetic(samples):
    """Average each path with its antithetic mirror (first half vs second half)."""
    half = len(samples) // 2
    return 0.5 * (samples[:half] + samples[half:])


def control_variate_adjust(Y, C, expected_C):
    """Return Y - beta * (C - E[C]) with the variance-minimising beta = Cov(Y, C) / Var(C).

    beta is estimated from the same sample (O(1/n) bias, negligible here).
    """
    cov = np.cov(Y, C, ddof=1)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    return Y - beta * (C - expected_C)
