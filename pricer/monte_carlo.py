import numpy as np

from .black_scholes import black_scholes_price
from .estimators import control_variate_adjust
from .payoffs import payoff
from .validation import validate_inputs


def _check_n_sims(n_sims, minimum):
    if n_sims < minimum:
        raise ValueError(f"n_sims must be at least {minimum}, got {n_sims}")


def simulate_terminal_prices(S0, T, r, sigma, n_sims, seed=None):
    """Exact GBM terminal prices under the risk-neutral measure."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_sims)
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)


def monte_carlo_price(S0, K, T, r, sigma, n_sims, option_type="call", seed=None):
    """Plain Monte Carlo. Returns (price, standard_error)."""
    validate_inputs(S0, K, T, r, sigma, option_type)
    _check_n_sims(n_sims, 2)

    S_T = simulate_terminal_prices(S0, T, r, sigma, n_sims, seed)
    disc_payoffs = np.exp(-r * T) * payoff(S_T, K, option_type)

    price = np.mean(disc_payoffs)
    std_error = np.std(disc_payoffs, ddof=1) / np.sqrt(n_sims)
    return price, std_error


def monte_carlo_price_antithetic(S0, K, T, r, sigma, n_sims, option_type="call", seed=None):
    """Antithetic variates: each Z is paired with -Z. Returns (price, standard_error).

    n_sims is the total number of payoff evaluations (n_sims // 2 pairs),
    so the cost matches the other methods.
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    _check_n_sims(n_sims, 4)

    rng = np.random.default_rng(seed)
    half_n = n_sims // 2
    Z = rng.standard_normal(half_n)

    drift = (r - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)
    S_T_1 = S0 * np.exp(drift + vol * Z)
    S_T_2 = S0 * np.exp(drift - vol * Z)

    paired = 0.5 * (payoff(S_T_1, K, option_type) + payoff(S_T_2, K, option_type))
    disc_paired = np.exp(-r * T) * paired

    price = np.mean(disc_paired)
    std_error = np.std(disc_paired, ddof=1) / np.sqrt(half_n)
    return price, std_error


def monte_carlo_price_control_variate(S0, K, T, r, sigma, n_sims, option_type="call", seed=None):
    """Control variate using the discounted terminal stock price.

    Under the risk-neutral measure E[exp(-rT) * S_T] = S0 exactly, so
        Y_cv = Y - beta * (C - S0),   Y = discounted payoff, C = exp(-rT) * S_T
    has the same mean as Y but lower variance. beta is the variance-minimising
    coefficient Cov(Y, C) / Var(C), estimated from the same sample (this adds a
    negligible O(1/n) bias). Returns (price, standard_error).
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    _check_n_sims(n_sims, 2)

    S_T = simulate_terminal_prices(S0, T, r, sigma, n_sims, seed)
    Y = np.exp(-r * T) * payoff(S_T, K, option_type)
    C = np.exp(-r * T) * S_T

    cov = np.cov(Y, C, ddof=1)
    beta = cov[0, 1] / cov[1, 1]

    Y_cv = Y - beta * (C - S0)
    price = np.mean(Y_cv)
    std_error = np.std(Y_cv, ddof=1) / np.sqrt(n_sims)
    return price, std_error


def monte_carlo_price_antithetic_control_variate(S0, K, T, r, sigma, n_sims, option_type="call", seed=None):
    """Antithetic variates and the stock-price control variate together.

    Each normal Z is paired with -Z; the pair-averaged payoff is then corrected
    with the pair-averaged discounted stock price (mean S0). n_sims is the total
    number of payoff evaluations; the standard error is taken over the
    n_sims // 2 independent pairs. Returns (price, standard_error).
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    _check_n_sims(n_sims, 4)

    rng = np.random.default_rng(seed)
    half_n = n_sims // 2
    Z = rng.standard_normal(half_n)

    drift = (r - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)
    S_T_1 = S0 * np.exp(drift + vol * Z)
    S_T_2 = S0 * np.exp(drift - vol * Z)

    disc = np.exp(-r * T)
    Y = disc * 0.5 * (payoff(S_T_1, K, option_type) + payoff(S_T_2, K, option_type))
    C = disc * 0.5 * (S_T_1 + S_T_2)

    Y_cv = control_variate_adjust(Y, C, S0)
    price = np.mean(Y_cv)
    std_error = np.std(Y_cv, ddof=1) / np.sqrt(half_n)
    return price, std_error


def main():
    S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
    n_sims = 100_000
    option_type = "call"

    bs_price = black_scholes_price(S0, K, T, r, sigma, option_type)
    print(f"Black-Scholes (exact): {bs_price:.4f}\n")

    methods = [
        ("Baseline MC", monte_carlo_price),
        ("Antithetic", monte_carlo_price_antithetic),
        ("Control variate", monte_carlo_price_control_variate),
    ]
    base_se = None
    print(f"{'Method':<17}{'Price':>9}{'95% CI +/-':>13}{'SE':>10}{'Var. reduction':>16}")
    for name, fn in methods:
        price, se = fn(S0, K, T, r, sigma, n_sims, option_type, seed=42)
        if base_se is None:
            base_se = se
        vrf = (base_se / se) ** 2
        print(f"{name:<17}{price:>9.4f}{1.96 * se:>13.4f}{se:>10.5f}{vrf:>14.2f}x")


if __name__ == "__main__":
    main()
