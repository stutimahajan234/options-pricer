"""Benchmark the Numba kernels against the NumPy implementations.

Run from the repo root after `pip install -e ".[fast]"`:
    python3 examples/performance_benchmark.py

Prints Markdown tables. Absolute numbers depend on your machine (cores, CPU), so
quote your own run. Speedup has two sources: fusing simulation, monitoring and
payoff accumulation into one pass (a single-thread gain), and spreading paths
across cores (a gain that grows with core count).
"""
import os
import time

import numba

from pricer import asian_price_mc, barrier_price_mc
from pricer.fast import asian_price_fast, barrier_price_fast

PARAMS = dict(S0=100, K=100, T=1, r=0.05, sigma=0.2)
N_PATHS = 200_000
ASIAN_STEPS, BARRIER_STEPS = 50, 52
REPEATS = 5


def best_of(fn, repeats=REPEATS):
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def runners(n_paths):
    return {
        f"Asian call, {ASIAN_STEPS} dates, antithetic + CV": (
            lambda: asian_price_mc(**PARAMS, n_steps=ASIAN_STEPS, n_paths=n_paths, seed=1,
                                   antithetic=True, control_variate=True),
            lambda: asian_price_fast(**PARAMS, n_steps=ASIAN_STEPS, n_paths=n_paths, seed=1,
                                     antithetic=True, control_variate=True),
        ),
        f"Down-and-out call, {BARRIER_STEPS} dates, CV": (
            lambda: barrier_price_mc(**PARAMS, H=90, n_steps=BARRIER_STEPS, n_paths=n_paths,
                                     barrier_type="down-and-out", seed=1, control_variate=True),
            lambda: barrier_price_fast(**PARAMS, H=90, n_steps=BARRIER_STEPS, n_paths=n_paths,
                                       barrier_type="down-and-out", seed=1, control_variate=True),
        ),
    }


def main():
    max_threads = numba.get_num_threads()
    print(f"Machine: {os.cpu_count()} logical CPUs, Numba using up to {max_threads} threads\n")

    start = time.perf_counter()
    asian_price_fast(**PARAMS, n_steps=ASIAN_STEPS, n_paths=1000, antithetic=True, control_variate=True)
    barrier_price_fast(**PARAMS, H=90, n_steps=BARRIER_STEPS, n_paths=1000,
                       barrier_type="down-and-out", control_variate=True)
    print(f"JIT compile/load time: {time.perf_counter() - start:.1f}s "
          "(a few seconds on the first run, cached on disk afterwards)\n")

    print(f"### Speed at {N_PATHS:,} paths (best of {REPEATS})\n")
    print("| Product | NumPy | Numba, 1 thread | Numba, all threads | Speedup (1 thread) | Speedup (all threads) |")
    print("|---|---|---|---|---|---|")
    for name, (numpy_run, fast_run) in runners(N_PATHS).items():
        t_numpy = best_of(numpy_run)
        numba.set_num_threads(1)
        t_one = best_of(fast_run)
        numba.set_num_threads(max_threads)
        t_all = best_of(fast_run)
        print(f"| {name} | {N_PATHS / t_numpy:,.0f} paths/s | {N_PATHS / t_one:,.0f} paths/s | "
              f"{N_PATHS / t_all:,.0f} paths/s | {t_numpy / t_one:.2f}x | {t_numpy / t_all:.2f}x |")

    if max_threads > 1:
        print("\n### Thread scaling (Asian call)\n")
        print("| Threads | Time | Speedup vs 1 thread |")
        print("|---|---|---|")
        fast_run = runners(N_PATHS)[f"Asian call, {ASIAN_STEPS} dates, antithetic + CV"][1]
        base = None
        threads = 1
        while threads <= max_threads:
            numba.set_num_threads(threads)
            t = best_of(fast_run)
            base = base or t
            print(f"| {threads} | {t:.3f}s | {base / t:.2f}x |")
            threads *= 2
        numba.set_num_threads(max_threads)

    big = 5_000_000
    numpy_bytes = big * ASIAN_STEPS * 8
    fast_bytes = 2 * (big // 2) * 8
    print("\n### Memory\n")
    print(f"At {big:,} paths x {ASIAN_STEPS} dates the NumPy version must hold a path matrix of "
          f"{numpy_bytes / 1e9:.1f} GB (before temporaries); the Numba kernel never stores paths and "
          f"keeps only {fast_bytes / 1e6:.0f} MB of per-sample results.")
    start = time.perf_counter()
    price, se = asian_price_fast(**PARAMS, n_steps=ASIAN_STEPS, n_paths=big, seed=1,
                                 antithetic=True, control_variate=True)
    elapsed = time.perf_counter() - start
    print(f"\nNumba, {big:,} paths: price {price:.4f}, se {se:.5f}, "
          f"{elapsed:.1f}s ({big / elapsed:,.0f} paths/s)")


if __name__ == "__main__":
    main()
