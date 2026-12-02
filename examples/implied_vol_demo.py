"""Round-trip demo: price an option, recover its volatility, compare solvers.

Run from the repo root after `pip install -e .`:
    python3 examples/implied_vol_demo.py
"""
from pricer import black_scholes_price, implied_volatility

S0, T, r, TRUE_SIGMA = 100, 0.5, 0.05, 0.25


def main():
    print(f"True sigma = {TRUE_SIGMA}, S0 = {S0}, T = {T}, r = {r}\n")
    print(f"{'Strike':>7}{'Type':>6}{'Price':>10}{'Implied vol':>13}{'Newton iters':>14}{'Bisection iters':>17}")
    for K in (70, 85, 100, 115, 140):
        option_type = "put" if K < S0 else "call"  # trade the out-of-the-money side
        price = black_scholes_price(S0, K, T, r, TRUE_SIGMA, option_type)
        iv, newton = implied_volatility(price, S0, K, T, r, option_type, return_iterations=True)
        _, bisect = implied_volatility(price, S0, K, T, r, option_type,
                                       use_newton=False, return_iterations=True)
        print(f"{K:>7}{option_type:>6}{price:>10.4f}{iv:>13.6f}{newton:>14}{bisect:>17}")


if __name__ == "__main__":
    main()
