import numpy as np
from black_scholes import black_scholes_price

def simulate_terminal_prices(S0, T, r, sigma, n_sims, seed=None):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_sims)
    S_T = S0 * np.exp((r-0.5 * sigma**2 )*T + sigma * np.sqrt(T)*Z)
    return S_T

def monte_carlo_price(S0, K, T, r, sigma, n_sims, option_type="call", seed=None):
    S_T = simulate_terminal_prices(S0, T, r, sigma, n_sims, seed)
    if option_type == "call":
        payoffs = np.maximum(S_T - K, 0)
    elif option_type == "put":
        payoffs = np.maximum(K - S_T, 0)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    
    price = np.exp(-r * T) * np.mean(payoffs)
    SE = np.exp(r*T) * (np.std(payoffs))/(np.sqrt(n_sims))

    return price, SE

if __name__ == "__main__":
    S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
    n_sims = 100_000

    bs_price = black_scholes_price(S0, K, T, r, sigma, "call")
    mc_price, se = monte_carlo_price(S0, K, T, r, sigma, n_sims, "call", seed=42)

    print(f"Black-Scholes Price: {bs_price:.4f}")
    print(f"Monte Carlo Price:   {mc_price:.4f} (+/- {1.96*se:.4f})")



