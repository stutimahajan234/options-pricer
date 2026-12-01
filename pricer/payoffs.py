import numpy as np


def payoff(S_T, K, option_type):
    """Vanilla European payoff evaluated on an array of terminal prices."""
    if option_type == "call":
        return np.maximum(S_T - K, 0.0)
    if option_type == "put":
        return np.maximum(K - S_T, 0.0)
    raise ValueError("option_type must be 'call' or 'put'")
