import numpy as np
from scipy.stats import norm

from .validation import validate_inputs


def black_scholes_price(S0, K, T, r, sigma, option_type="call"):
    """Closed-form Black-Scholes price of a European option.

    S0 : current stock price
    K : strike price
    T : time to expiry (years)
    r : risk-free rate (annualised, continuously compounded)
    sigma : volatility (annualised)
    option_type : "call" or "put"
    """
    validate_inputs(S0, K, T, r, sigma, option_type)

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


if __name__ == "__main__":
    S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
    print(black_scholes_price(S0, K, T, r, sigma, "call"))
    print(black_scholes_price(S0, K, T, r, sigma, "put"))
