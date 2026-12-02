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
5. **Greeks** - analytical delta, gamma, vega, theta and rho, plus Monte Carlo
   estimators (pathwise, likelihood ratio, finite differences).
6. **Implied volatility** - a safeguarded Newton-Raphson solver with
   no-arbitrage checks.
7. **Path-dependent options** - multi-step GBM paths, arithmetic Asian options
   (with a geometric-Asian control variate) and barrier options (with a
   discrete-monitoring correction).
8. **Unified variance analysis** - every variance-reduction method compared
   across European, Asian and barrier options by standard error, variance
   reduction, runtime and paths needed for a target precision.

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

## Path-dependent options

`pricer.simulate_gbm_paths` generates multi-step GBM paths (exact log-steps,
seeded, optional antithetic pairing). Two path-dependent products are built on
it, both with discrete monitoring dates t_i = i * T / n.

### Arithmetic Asian option

The arithmetic average has no closed form, so it is priced by Monte Carlo.
The **geometric** average does have one (`pricer.geometric_asian_price`), and
since the two averages are almost perfectly correlated, the geometric payoff is
an excellent control variate.

Call, S0 = K = 100, T = 1, r = 5%, sigma = 20%, 50 monitoring dates, 100,000
paths, seed 42 (reproduce with `python3 examples/exotics_demo.py`):

| Method | Price | Std. error | Variance reduction |
|---|---|---|---|
| Plain MC | 5.8825 | 0.02564 | 1.0x |
| Antithetic | 5.8346 | 0.01761 | 2.1x |
| Control variate (geometric Asian) | 5.8584 | 0.00070 | 1327x |
| Antithetic + control variate | 5.8581 | 0.00074 | 1196x |

- The control variate cuts the standard error by a factor of about 36 at no
  extra simulation cost.
- Combining it with antithetic pairing does not help here: pairing halves the
  number of independent samples, and the control variate has already removed
  almost all the variance.
- Sanity bounds hold: geometric Asian (5.641) < arithmetic Asian (5.858) <
  European call (10.451).

### Barrier options

Knock-in and knock-out options, up and down barriers, calls and puts (zero
rebate). Three prices are provided:
- `barrier_price_continuous`: Reiner-Rubinstein closed form, continuous
  monitoring.
- `barrier_price_bgk`: the same closed form with the Broadie-Glasserman-Kou
  barrier shift, H * exp(+/- 0.5826 * sigma * sqrt(dt)), an approximation for
  discrete monitoring.
- `barrier_price_mc`: Monte Carlo with discrete monitoring, with optional
  antithetic and control-variate (vanilla payoff) variance reduction.

Down-and-out call, S0 = K = 100, H = 90, T = 1, r = 5%, sigma = 20%, weekly
monitoring (52 dates), 100,000 paths, seed 42:

| Price | Value |
|---|---|
| European call (no barrier) | 10.4506 |
| Closed form, continuous monitoring | 8.6655 |
| Closed form, BGK-adjusted (discrete) | 9.1736 |
| Monte Carlo, discrete, plain | 9.2374 (se 0.0467) |
| Monte Carlo, discrete, control variate | 9.1726 (se 0.0150) |

- Monitoring frequency matters: the continuous formula understates this
  weekly-monitored knock-out by about 0.51 (5.5%), because continuous
  monitoring knocks the option out more often. The BGK shift closes the gap.
- The control variate gives a 9.7x variance reduction on the barrier payoff.
- All eight type/option combinations, with strikes on both sides of the
  barrier, agree between the Monte Carlo and BGK prices.

## Variance reduction summary

One comparison of all methods on all three products at equal cost (100,000
simulated paths, seed 42). Reproduce with
`python3 examples/variance_analysis.py`, which also writes the figure below.

![Variance reduction: convergence and variance reduction factors](docs/variance_reduction.png)

| Product | Method | Std. error | Variance reduction | Paths for SE = 0.01 |
|---|---|---|---|---|
| European call | Plain MC | 0.04677 | 1.0x | 2,187,424 |
| | Antithetic | 0.03308 | 2.0x | 1,094,081 |
| | Control variate | 0.01788 | 6.8x | 319,518 |
| | Antithetic + control variate | 0.00880 | 28.3x | 77,403 |
| Asian call (50 dates) | Plain MC | 0.02564 | 1.0x | 657,408 |
| | Antithetic | 0.01761 | 2.1x | 310,088 |
| | Control variate | 0.00070 | 1327x | 496 |
| | Antithetic + control variate | 0.00074 | 1196x | 550 |
| Down-and-out call (H = 90) | Plain MC | 0.04669 | 1.0x | 2,179,995 |
| | Antithetic | 0.03641 | 1.6x | 1,325,541 |
| | Control variate | 0.01500 | 9.7x | 225,112 |
| | Antithetic + control variate | 0.01482 | 9.9x | 219,670 |

**What the analysis shows**
- **Which technique wins depends on the payoff.** For the European call the
  two techniques stack (28x combined, against 2x and 6.8x alone), because
  antithetic pairing removes the odd part of the noise and the control variate
  removes the linear part. For the Asian option the geometric-average control
  variate does almost all the work (1327x), and adding antithetic pairing
  slightly hurts because it halves the number of independent samples. For the
  barrier option the control variate gives about 10x and antithetic adds little.
- **Cost-adjusted efficiency tracks variance reduction.** Control variates reuse
  the same paths, so their extra cost per path is negligible. The script also
  prints a work-normalised efficiency column (precision per second); on the
  Asian and barrier options, where path simulation dominates the runtime, it
  stays within about 15% of the variance reduction factor. The European call
  runs in a few milliseconds, so timing noise dominates there. Absolute
  runtimes depend on your machine.
- **Fewer paths for the same precision.** Reaching a standard error of 0.01 on
  the Asian option takes about 657,000 plain paths but only about 500 with the
  control variate.
- **Every method converges at the theoretical rate.** Fitted log-log slopes of
  standard error against path count are -0.49 to -0.50 for all four methods
  (theory: -0.5); variance reduction shifts the line down without changing its
  slope.

## Project structure

```
options-pricer/
├── pricer/
│   ├── __init__.py          # public API
│   ├── black_scholes.py     # exact Black-Scholes pricing formula
│   ├── monte_carlo.py       # baseline, antithetic and control-variate MC
│   ├── greeks.py            # analytical Black-Scholes Greeks
│   ├── paths.py             # multi-step GBM path simulation
│   ├── asian.py             # geometric (closed form) and arithmetic (MC) Asian options
│   ├── barrier.py           # barrier options: closed form, BGK shift, Monte Carlo
│   ├── estimators.py        # shared SE / antithetic / control-variate helpers
│   ├── analysis.py          # cross-method variance, runtime and convergence study
│   ├── implied_vol.py       # safeguarded Newton implied volatility solver
│   ├── mc_greeks.py         # pathwise, likelihood-ratio and finite-difference Greeks
│   ├── payoffs.py           # option payoff functions
│   └── validation.py        # shared input checks
├── tests/                   # pytest suite
├── examples/
│   ├── convergence_analysis.py   # generates the convergence plot
│   ├── greeks_comparison.py      # analytical vs Monte Carlo Greeks table
│   ├── implied_vol_demo.py       # implied vol round trip and solver comparison
│   ├── exotics_demo.py           # Asian and barrier option tables
│   └── variance_analysis.py      # unified comparison table and plot
├── docs/
│   └── variance_reduction.png    # generated by variance_analysis.py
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
- GBM paths are martingales after discounting, have the right log-return mean
  and variance, and antithetic rows mirror each other exactly.
- The geometric Asian closed form matches an independent brute-force
  simulation (and reduces to Black-Scholes for a single monitoring date); every
  Asian variant agrees with a high-precision reference, and the control-variate
  standard error matches the spread across 300 seeds.
- Barrier closed forms match discrete Monte Carlo (via the BGK shift) for all
  four barrier types, calls and puts, with the strike on both sides of the
  barrier; knock-in + knock-out = vanilla; far barriers recover the vanilla
  price; invalid barrier setups raise errors.
- The variance study's derived columns follow their definitions, all methods
  agree on each product's price, results are reproducible apart from timing,
  and every method converges at the 1/sqrt(n) rate (fitted log-log slope
  within 0.06 of -0.5).
- Results are reproducible for a fixed seed, and invalid inputs raise errors.

## Concepts used

- Geometric Brownian Motion (GBM) for simulating stock prices
- Risk-neutral pricing
- Black-Scholes formula (d1, d2, cumulative normal distribution)
- Monte Carlo simulation and standard error
- Variance reduction: antithetic variates and control variates (with
  optimal coefficient)
- Greeks: pathwise, likelihood-ratio and finite-difference estimators
- Newton-Raphson with a bisection safeguard
- Path-dependent payoffs and discrete vs continuous barrier monitoring
  (Broadie-Glasserman-Kou correction)

## Possible extensions

- American option pricing (binomial tree and Longstaff-Schwartz least-squares
  Monte Carlo).
- Stochastic volatility (Heston) with calibration to an implied volatility
  surface.
- Quasi-Monte Carlo (Sobol sequences) and a faster simulation core.
