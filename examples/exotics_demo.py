"""Asian and barrier option demos with variance-reduction and monitoring comparisons.

Run from the repo root after `pip install -e .`:
    python3 examples/exotics_demo.py
"""
from pricer import (
    asian_price_mc,
    barrier_price_bgk,
    barrier_price_continuous,
    barrier_price_mc,
    black_scholes_price,
    geometric_asian_price,
)

PARAMS = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
SEED = 42


def asian_demo(n_steps=50, n_paths=100_000):
    print(f"Arithmetic Asian call, {n_steps} monitoring dates, {n_paths:,} paths, seed {SEED}")
    print(f"(geometric Asian closed form: {geometric_asian_price(**PARAMS, n_steps=n_steps):.4f}; "
          f"European call: {black_scholes_price(**PARAMS):.4f})\n")
    variants = [
        ("Plain MC", {}),
        ("Antithetic", {"antithetic": True}),
        ("Control variate (geometric)", {"control_variate": True}),
        ("Antithetic + control variate", {"antithetic": True, "control_variate": True}),
    ]
    base_se = None
    print(f"{'Method':<31}{'Price':>9}{'Std. error':>12}{'Var. reduction':>16}")
    for name, flags in variants:
        price, se = asian_price_mc(**PARAMS, n_steps=n_steps, n_paths=n_paths, seed=SEED, **flags)
        base_se = base_se or se
        print(f"{name:<31}{price:>9.4f}{se:>12.5f}{(base_se / se) ** 2:>14.1f}x")


def barrier_demo(H=90, n_steps=52, n_paths=100_000):
    print(f"\nDown-and-out call, H = {H}, {n_steps} monitoring dates (weekly), {n_paths:,} paths, seed {SEED}")
    kwargs = dict(**PARAMS, H=H, barrier_type="down-and-out")
    plain, se_plain = barrier_price_mc(**kwargs, n_steps=n_steps, n_paths=n_paths, seed=SEED)
    cv, se_cv = barrier_price_mc(**kwargs, n_steps=n_steps, n_paths=n_paths, seed=SEED,
                                 control_variate=True)
    print(f"{'European call (no barrier)':<38}{black_scholes_price(**PARAMS):>9.4f}")
    print(f"{'Closed form, continuous monitoring':<38}{barrier_price_continuous(**kwargs):>9.4f}")
    print(f"{'Closed form, BGK-adjusted (discrete)':<38}{barrier_price_bgk(**kwargs, n_steps=n_steps):>9.4f}")
    print(f"{'Monte Carlo, discrete (plain)':<38}{plain:>9.4f}   se {se_plain:.5f}")
    print(f"{'Monte Carlo, discrete (control var.)':<38}{cv:>9.4f}   se {se_cv:.5f}"
          f"   ({(se_plain / se_cv) ** 2:.1f}x variance reduction)")


if __name__ == "__main__":
    asian_demo()
    barrier_demo()
