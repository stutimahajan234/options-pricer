"""Shared input validation so every pricer fails loudly on bad inputs."""

VALID_OPTION_TYPES = ("call", "put")


def validate_inputs(S0, K, T, r, sigma, option_type):
    if S0 <= 0:
        raise ValueError(f"S0 must be positive, got {S0}")
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if option_type not in VALID_OPTION_TYPES:
        raise ValueError("option_type must be 'call' or 'put'")
