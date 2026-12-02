"""American option demo: binomial tree vs Longstaff-Schwartz Monte Carlo.

Run from the repo root after `pip install -e .`:
    python3 examples/american_demo.py
"""
from pricer import binomial_price, black_scholes_price, lsm_american_price

SEED = 1
N_PATHS = 100_000
DATES_PER_YEAR = 50
TREE_STEPS_PER_DATE = 60


def put_benchmark():
    print(f"American puts, K = 40, r = 6%: exercise on {DATES_PER_YEAR} dates per year, "
          f"{N_PATHS:,} paths, seed {SEED}\n")
    header = (f"{'S0':>4}{'sigma':>7}{'T':>4}{'European':>10}{'American':>10}{'Bermudan':>10}"
              f"{'LSM plain (se)':>20}{'LSM + CV (se)':>20}")
    print(header)
    print("-" * len(header))
    cases = [(36, 0.2, 1), (38, 0.2, 1), (40, 0.2, 1), (44, 0.2, 1), (36, 0.4, 1), (36, 0.2, 2)]
    for S0, sigma, T in cases:
        params = dict(S0=S0, K=40, T=T, r=0.06, sigma=sigma)
        dates = DATES_PER_YEAR * T
        tree_steps = dates * TREE_STEPS_PER_DATE
        european = black_scholes_price(**params, option_type="put")
        american = binomial_price(**params, n_steps=tree_steps, option_type="put")
        bermudan = binomial_price(**params, n_steps=tree_steps, option_type="put",
                                  exercise_every=TREE_STEPS_PER_DATE)
        plain, se_plain = lsm_american_price(**params, n_steps=dates, n_paths=N_PATHS,
                                             option_type="put", seed=SEED)
        cv, se_cv = lsm_american_price(**params, n_steps=dates, n_paths=N_PATHS,
                                       option_type="put", seed=SEED, control_variate=True)
        print(f"{S0:>4}{sigma:>7}{T:>4}{european:>10.3f}{american:>10.3f}{bermudan:>10.3f}"
              f"{f'{plain:.3f} ({se_plain:.3f})':>20}{f'{cv:.3f} ({se_cv:.3f})':>20}")


def dividend_call():
    q = 0.08
    params = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
    print(f"\nCall with a {q:.0%} dividend yield (S0 = K = 100, T = 1, r = 5%, sigma = 20%)\n")
    european = black_scholes_price(**params, option_type="call", q=q)
    american = binomial_price(**params, n_steps=3000, option_type="call", q=q)
    bermudan = binomial_price(**params, n_steps=3000, option_type="call", q=q, exercise_every=60)
    lsm, se = lsm_american_price(**params, n_steps=50, n_paths=N_PATHS, option_type="call",
                                 q=q, seed=SEED, control_variate=True)
    no_div = binomial_price(**params, n_steps=3000, option_type="call")
    print(f"{'European':<28}{european:>8.4f}")
    print(f"{'American (tree)':<28}{american:>8.4f}   early-exercise premium {american - european:.4f}")
    print(f"{'Bermudan, 50 dates (tree)':<28}{bermudan:>8.4f}")
    print(f"{'LSM, 50 dates + CV':<28}{lsm:>8.4f}   se {se:.4f}")
    print(f"{'No dividends: American call':<28}{no_div:>8.4f}   (equals the European call)")


if __name__ == "__main__":
    put_benchmark()
    dividend_call()
