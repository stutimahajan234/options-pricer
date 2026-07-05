# Options Pricer - Black-Scholes & Monte Carlo with Variance Reduction

A Python project that prices European options two different ways - using the
exact Black-Scholes formula, and using Monte Carlo simulation - and shows how
**variance reduction techniques** (antithetic variates and control variates)
make Monte Carlo estimates more accurate without running more simulations.

## What this project does

1. **Black-Scholes pricer** - calculates the exact theoretical price of a
   European call/put option using the closed-form formula.
2. **Monte Carlo pricer** - simulates thousands of random stock price paths
   (using Geometric Brownian Motion) and estimates the option price from
   their average payoff.
3. **Variance reduction** - improves the Monte Carlo estimate using:
   - **Antithetic variates**: pairs each random simulation with its mirror
     opposite, so extreme outcomes cancel out and the average settles faster.
   - **Control variates**: uses the known exact Black-Scholes price to
     correct the noise in the Monte Carlo estimate.
4. **Convergence analysis** - plots how the Monte Carlo price and its
   uncertainty change as the number of simulations increases, and compares
   it against the Black-Scholes benchmark.

## Why this matters

Monte Carlo simulation is powerful because it can price options that
Black-Scholes can't handle (like path-dependent or American options), but
it's noisy - you need a lot of simulations to get a precise answer.
Variance reduction techniques let you get a more reliable estimate
**without** paying for extra simulations, which matters a lot when
simulations are computationally expensive.

## Results

| Method | Price | 95% Confidence Interval | 
|---|---|---|
| Black-Scholes (exact) | 10.4506 | - |
| Monte Carlo (baseline) | 10.4205 | ± 0.1013 |
| Monte Carlo (antithetic variates) | 10.4673 | ± 0.0648 |
| Monte Carlo (control variate) | 10.4506 | ± 0.0000* |

*The control variate result is a simplified, illustrative case — it uses
the same European option as its own control, which perfectly cancels the
noise. In a more realistic setup (e.g. pricing a path-dependent option
using a European option as the control), the variance reduction would be
real but not perfect. This simplified version was chosen to clearly
demonstrate the mechanism given project time constraints.

**Key takeaway:** antithetic variates reduced the standard error by about
36% compared to baseline Monte Carlo, using the exact same number of
simulations.

## Project structure

```
options_pricer/
├── black_scholes.py         # Exact Black-Scholes pricing formula
├── monte_carlo.py           # Monte Carlo pricer + variance reduction methods
├── convergence_analysis.py  # Generates convergence plots
├── requirements.txt         # Python dependencies
└── README.md
```

## How to run it

1. Clone this repo and move into the folder:
   ```bash
   git clone https://github.com/stutimahajan234/options-pricer.git
   cd options-pricer
   ```

2. Set up a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. Run the Black-Scholes pricer:
   ```bash
   python3 black_scholes.py
   ```

4. Run the Monte Carlo pricer (baseline, antithetic, and control variate
   comparisons):
   ```bash
   python3 monte_carlo.py
   ```

5. Generate the convergence plot:
   ```bash
   python3 convergence_analysis.py
   ```

## Concepts used

- Geometric Brownian Motion (GBM) for simulating stock prices
- Risk-neutral pricing
- Black-Scholes formula (d1, d2, cumulative normal distribution)
- Monte Carlo simulation and standard error
- Variance reduction: antithetic variates and control variates

## Possible extensions

- Extend control variates to a genuinely path-dependent option (e.g. an
  Asian option), using the European option as a correlated-but-not-identical
  control variate, with an optimally chosen scaling constant.
- Add Greeks (Delta, Vega, Theta) via finite-difference approximation.
- Add American option pricing using a binomial tree model.
