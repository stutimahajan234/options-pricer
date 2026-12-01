import numpy as np
import matplotlib.pyplot as plt
from black_scholes import black_scholes_price
from monte_carlo import monte_carlo_price

def main():
    S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
    option_type = "call"

    sim_counts = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000]

    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type)

    mc_prices = []
    mc_errors = []

    for n in sim_counts:
        price, se = monte_carlo_price(S0, K, T, r, sigma, n, option_type, seed=42)
        mc_prices.append(price)
        mc_errors.append(se)

    plt.figure(figsize=(10, 6))
    plt.errorbar(sim_counts, mc_prices, yerr=[1.96*e for e in mc_errors],
                 fmt='o-', capsize=4, label="Monte Carlo Price (95% CI)")
    plt.axhline(y=bs_price, color='r', linestyle='--', label=f"Black-Scholes Price ({bs_price:.4f})")
    plt.xscale('log')
    plt.xlabel("Number of Simulations (log scale)")
    plt.ylabel("Option Price")
    plt.title("Monte Carlo Convergence to Black-Scholes Price")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("convergence_baseline.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
