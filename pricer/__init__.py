"""Options pricer: Black-Scholes and Monte Carlo with variance reduction."""

from .asian import asian_price_mc, geometric_asian_price
from .barrier import (
    barrier_price_bgk,
    barrier_price_continuous,
    barrier_price_mc,
)
from .american import binomial_price, lsm_american_price
from .analysis import (
    convergence_study,
    fit_loglog_slope,
    standard_products,
    variance_study,
)
from .black_scholes import black_scholes_price
from .greeks import bs_greeks
from .implied_vol import implied_volatility
from .mc_greeks import monte_carlo_greeks
from .monte_carlo import (
    monte_carlo_price,
    monte_carlo_price_antithetic,
    monte_carlo_price_antithetic_control_variate,
    monte_carlo_price_control_variate,
    simulate_terminal_prices,
)
from .paths import simulate_gbm_paths

__all__ = [
    "asian_price_mc",
    "binomial_price",
    "barrier_price_bgk",
    "barrier_price_continuous",
    "barrier_price_mc",
    "black_scholes_price",
    "geometric_asian_price",
    "lsm_american_price",
    "simulate_gbm_paths",
    "bs_greeks",
    "convergence_study",
    "fit_loglog_slope",
    "standard_products",
    "variance_study",
    "implied_volatility",
    "monte_carlo_greeks",
    "monte_carlo_price",
    "monte_carlo_price_antithetic",
    "monte_carlo_price_antithetic_control_variate",
    "monte_carlo_price_control_variate",
    "simulate_terminal_prices",
]
