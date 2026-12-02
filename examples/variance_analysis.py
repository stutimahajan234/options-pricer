"""Unified variance-reduction analysis: table plus plot.

Run from the repo root after `pip install -e .`:
    python3 examples/variance_analysis.py

Writes docs/variance_reduction.png. Runtimes depend on your machine; the
standard errors and variance reduction factors are deterministic (seeded).
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from pricer import convergence_study, fit_loglog_slope, standard_products, variance_study
from pricer.analysis import METHODS

N_PATHS = 100_000
TARGET_SE = 0.01
SEED = 42
LABELS = {
    "plain": "Plain MC",
    "antithetic": "Antithetic",
    "control_variate": "Control variate",
    "both": "Antithetic + control variate",
}
COLORS = {"plain": "#6b7280", "antithetic": "#2563eb", "control_variate": "#dc2626", "both": "#16a34a"}


def print_table(rows):
    print(f"{N_PATHS:,} paths per method, seed {SEED}; paths needed for SE = {TARGET_SE}\n")
    header = (f"{'Product':<28}{'Method':<30}{'Price':>9}{'Std err':>10}"
              f"{'Var. red.':>11}{'Time':>9}{'Efficiency':>12}{'Paths for SE':>14}")
    print(header)
    print("-" * len(header))
    last = None
    for r in rows:
        name = r["product"] if r["product"] != last else ""
        last = r["product"]
        print(f"{name:<28}{LABELS[r['method']]:<30}{r['price']:>9.4f}{r['se']:>10.5f}"
              f"{r['variance_reduction']:>10.1f}x{r['seconds'] * 1000:>7.0f}ms"
              f"{r['efficiency']:>11.1f}x{r['paths_for_target_se']:>14,}")


def make_plot(rows, products, path="docs/variance_reduction.png"):
    sizes = [1_000, 4_000, 16_000, 64_000, 256_000]
    asian_name = next(n for n in products if n.startswith("Asian"))
    study = convergence_study(products[asian_name], sizes, seed=SEED)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4))

    for method in METHODS:
        ses = study[method]
        slope = fit_loglog_slope(sizes, ses)
        ax1.plot(sizes, ses, "o-", color=COLORS[method],
                 label=f"{LABELS[method]} (slope {slope:.2f})")
    guide = study["plain"][0] * np.sqrt(sizes[0] / np.array(sizes))
    ax1.plot(sizes, guide, "--", color="black", alpha=0.4, label="1/sqrt(n) reference")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Number of simulated paths")
    ax1.set_ylabel("Standard error of price")
    ax1.set_title(f"Convergence: {asian_name}")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=9)

    names = list(products)
    width = 0.2
    x = np.arange(len(names))
    for i, method in enumerate(METHODS):
        values = [next(r["variance_reduction"] for r in rows
                       if r["product"] == n and r["method"] == method) for n in names]
        bars = ax2.bar(x + (i - 1.5) * width, values, width, color=COLORS[method],
                       label=LABELS[method])
        for bar, v in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.12, f"{v:,.0f}x" if v >= 10 else f"{v:.1f}x",
                     ha="center", va="bottom", fontsize=8)
    ax2.set_yscale("log")
    ax2.set_ylim(0.6, 6000)
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.replace(" (", "\n(") for n in names])
    ax2.set_ylabel("Variance reduction vs plain MC (log scale)")
    ax2.set_title(f"Variance reduction at {N_PATHS:,} paths")
    ax2.grid(True, axis="y", which="both", alpha=0.25)
    ax2.legend(fontsize=9, loc="upper left")

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved {path}")
    for method in METHODS:
        print(f"  fitted log-log slope, {LABELS[method]}: {fit_loglog_slope(sizes, study[method]):.3f}")


def main():
    products = standard_products()
    rows = variance_study(products, n_paths=N_PATHS, seed=SEED, repeats=5, target_se=TARGET_SE)
    print_table(rows)
    make_plot(rows, products)


if __name__ == "__main__":
    main()
