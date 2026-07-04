import numpy as np
from scipy.stats import norm

def black_scholes_price(SO, K, T, r, sigma, option_type="call") :
    """
    SO : Current stock Price
    K : Strike Price
    T  : time to expiry (in years)
    r  : risk-free interest rate (annualized)
    sigma : volatility (annualized)
    option_type : "call" or "put"

    """
    d1 = (np.log(SO/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    if option_type == "call":
        price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    
    return price 
    
if __name__ == "__main__":
     S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
     print(black_scholes_price(S0, K, T, r, sigma, "call"))
     print(black_scholes_price(S0, K, T, r, sigma, "put"))
