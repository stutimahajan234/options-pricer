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
   - **Control variates**: corrects the payoff estimate using the discounted
     stock price, whose true expected value (S0) is known exactly.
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

European call, S0 = 100, K = 100, T = 1, r = 5%, sigma = 20%, 100,000 payoff
evaluations per method, seed = 42.

| Method | Price | 95% CI (+/-) | Std. error | Variance reduction |
|---|---|---|---|---|
| Black-Scholes (exact) | 10.4506 | - | - | - |
| Monte Carlo (baseline) | 10.4205 | 0.0917 | 0.04677 | 1.00x |
| Monte Carlo (antithetic) | 10.4673 | 0.0648 | 0.03308 | 2.00x |
| Monte Carlo (control variate) | 10.4668 | 0.0350 | 0.01788 | 6.85x |

*Variance reduction = (baseline SE / method SE)^2. Reproduce with
`python3 monte_carlo.py`.*

**Key takeaways**
- Antithetic variates cut the standard error by about 29% (2x variance
  reduction) at the same number of payoff evaluations.
- The control variate uses the discounted terminal stock price, whose
  expectation under the risk-neutral measure is exactly S0, with the
  variance-minimising coefficient beta = Cov(Y, C) / Var(C). It cuts the
  standard error by about 62% (about 6.9x variance reduction).
- Over 300 independent seeds, the reported standard errors matched the
  empirical spread of the estimates, so the error bars are honest.

## Greeks

Analytical Black-Scholes Greeks (`pricer.bs_greeks`) and three Monte Carlo
estimators (`pricer.monte_carlo_greeks`): **pathwise**, **likelihood ratio**
and **finite differences with common random numbers**. Each estimate comes
with a standard error.

European call, S0 = 100, K = 100, T = 1, r = 5%, sigma = 20%, 200,000 paths,
seed = 42 (reproduce with `python3 examples/greeks_comparison.py`):

| Greek | Analytical | Pathwise | Likelihood ratio | Finite difference |
|---|---|---|---|---|
| Delta | 0.6368 | 0.6358 (se 0.0013) | 0.6419 (se 0.0033) | 0.6358 (se 0.0013) |
| Gamma | 0.0188 | n/a | 0.0196 (se 0.0003) | 0.0187 (se 0.0002) |
| Vega | 37.524 | 37.683 (se 0.171) | 39.194 (se 0.659) | 37.684 (se 0.171) |
| Theta | -6.414 | n/a | n/a | -6.424 (se 0.020) |
| Rho | 53.233 | 53.117 (se 0.106) | n/a | 53.117 (se 0.106) |

**What the comparison shows**
- Pathwise and finite differences (sharing random numbers) agree closely and
  have the lowest variance for delta, vega and rho.
- Pathwise cannot estimate gamma for a vanilla option: the payoff kink makes
  its second derivative a delta function, so gamma needs the likelihood ratio
  method or finite differences.
- The likelihood ratio method needs no payoff smoothness, which is why it
  matters for discontinuous payoffs, but its standard errors are roughly
  2.5-4x larger here.
- Units are raw partial derivatives: vega is per 1.00 of volatility, theta is
  per year, rho is per 1.00 of rate.

## Implied volatility

`pricer.implied_volatility(price, S0, K, T, r, option_type)` inverts
Black-Scholes to find the volatility that reproduces a market price.

- **Safeguarded Newton-Raphson.** Newton steps use vega for quadratic
  convergence. Because the price is strictly increasing in sigma, the solver
  also keeps a shrinking bracket around the root and falls back to a bisection
  step whenever vega is tiny (deep in/out of the money, short expiry) or a
  Newton step would leave the bracket. It cannot diverge.
- **No-arbitrage checks.** Prices at or beyond the intrinsic/upper bounds, or
  non-finite prices, raise a clear `ValueError` instead of returning nonsense.
- **Tested on a wide grid.** 952 quotable cases (volatility 2%-300%, strikes
  50%-200% of spot, expiries 1 week-3 years, calls and puts, two rates): every
  one converged and repriced to within 1e-12 of the input price. Newton took
  7.1 iterations on average (max 26) against 39.1 for pure bisection, about
  5.5x fewer. Reproduce with `python3 examples/implied_vol_demo.py` and
  `pytest tests/test_implied_vol.py`.
- **Known limit.** Where vega is very small (for example a 1-week deep
  in-the-money option) the price barely depends on volatility, so the recovered
  sigma is only as accurate as the price (error up to ~3e-5 in the worst grid
  case), even though it reprices to machine precision.

## Project structure

```
options-pricer/
├── pricer/
│   ├── __init__.py          # public API
│   ├── black_scholes.py     # exact Black-Scholes pricing formula
│   ├── monte_carlo.py       # baseline, antithetic and control-variate MC
│   ├── greeks.py            # analytical Black-Scholes Greeks
│   ├── implied_vol.py       # safeguarded Newton implied volatility solver
│   ├── mc_greeks.py         # pathwise, likelihood-ratio and finite-difference Greeks
│   ├── payoffs.py           # option payoff functions
│   └── validation.py        # shared input checks
├── tests/                   # pytest suite
├── examples/
│   ├── convergence_analysis.py   # generates the convergence plot
│   ├── greeks_comparison.py      # analytical vs Monte Carlo Greeks table
│   └── implied_vol_demo.py       # implied vol round trip and solver comparison
├── pyproject.toml
├── requirements.txt
└── README.md
```

## How to run it

1. Clone this repo and move into the folder:
   ```bash
   git clone https://github.com/stutimahajan234/options-pricer.git
   cd options-pricer
   ```

2. Set up a virtual environment and install the package with test tools:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -e ".[dev]"
   ```

3. Run the Monte Carlo comparison (baseline, antithetic, control variate):
   ```bash
   python3 -m pricer
   ```

4. Generate the convergence plot:
   ```bash
   python3 examples/convergence_analysis.py
   ```

5. Run the tests:
   ```bash
   pytest
   ```

## Testing

The test suite checks that:
- Black-Scholes matches known reference prices and satisfies put-call parity
  across a grid of parameters.
- Every Monte Carlo method lands within 4 standard errors of the exact price
  for both calls and puts.
- Variance reduction holds: control variate SE < antithetic SE < baseline SE.
- Reported standard errors match the empirical spread of estimates across 1000
  independent seeds, so the error bars are honest.
- Analytical Greeks match numerical derivatives of the Black-Scholes price on
  several parameter sets, and satisfy the put-call relations for delta, gamma,
  vega, theta and rho.
- Every Monte Carlo Greek from every method lands within 4 standard errors of
  the analytical value, for both calls and puts.
- Implied volatility round-trips (price -> vol -> price) across a 952-case grid,
  agrees for calls and puts under put-call parity, and rejects prices outside
  no-arbitrage bounds; Newton needs at least 3x fewer iterations than bisection.
- Results are reproducible for a fixed seed, and invalid inputs raise errors.

## Concepts used

- Geometric Brownian Motion (GBM) for simulating stock prices
- Risk-neutral pricing
- Black-Scholes formula (d1, d2, cumulative normal distribution)
- Monte Carlo simulation and standard error
- Variance reduction: antithetic variates and control variates (with
  optimal coefficient)

## Possible extensions

- Price path-dependent options (e.g. an arithmetic Asian option), using the
  closed-form geometric Asian option as the control variate.
- Add Greeks (Delta, Vega, Theta) via finite-difference approximation.
- Add American option pricing using a binomial tree model.
