"""Compare analytical Greeks with the three Monte Carlo estimators.

Run from the repo root after `pip install -e .`:
    python3 examples/greeks_comparison.py
"""
from pricer import bs_greeks, monte_carlo_greeks

S0, K, T, r, sigma = 100, 100, 1, 0.05, 0.2
N_SIMS = 200_000
SEED = 42
GREEKS = ("delta", "gamma", "vega", "theta", "rho")
METHODS = ("pathwise", "lr", "fd")


def main(option_type="call"):
    params = dict(S0=S0, K=K, T=T, r=r, sigma=sigma)
    exact = bs_greeks(**params, option_type=option_type)
    estimates = {
        m: monte_carlo_greeks(**params, n_sims=N_SIMS, option_type=option_type,
                              method=m, seed=SEED)
        for m in METHODS
    }

    print(f"{option_type} | S0={S0} K={K} T={T} r={r} sigma={sigma} | {N_SIMS:,} paths\n")
    header = f"{'Greek':<8}{'Analytical':>12}" + "".join(f"{m:>22}" for m in METHODS)
    print(header)
    for g in GREEKS:
        row = f"{g:<8}{exact[g]:>12.4f}"
        for m in METHODS:
            if g in estimates[m]:
                est, se = estimates[m][g]
                row += f"{f'{est:.4f} (se {se:.4f})':>22}"
            else:
                row += f"{'n/a':>22}"
        print(row)


if __name__ == "__main__":
    main("call")
