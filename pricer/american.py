"""American (and Bermudan) option pricing.

binomial_price     : Cox-Ross-Rubinstein tree with early exercise (reference method).
lsm_american_price : Longstaff-Schwartz least-squares Monte Carlo.

Early exercise is only worth having for calls when the stock pays dividends, so
both pricers accept a continuous dividend yield q (default 0). With q = 0 an
American call equals the European call.

Exercise dates: the tree allows exercise at every step (or every `exercise_every`
steps, which gives a Bermudan option); LSM allows exercise at the n_steps
monitoring dates t_i = i * T / n_steps, i.e. a Bermudan option that approaches
the American value as n_steps grows. Comparing LSM with a tree restricted to
the same dates is therefore an exact like-for-like check.
"""
import numpy as np

from .black_scholes import black_scholes_price
from .estimators import control_variate_adjust, pair_antithetic, summarise
from .paths import simulate_gbm_paths
from .payoffs import payoff
from .validation import validate_inputs


def binomial_price(S0, K, T, r, sigma, n_steps, option_type="call", american=True,
                   q=0.0, exercise_every=1):
    """Cox-Ross-Rubinstein binomial tree price.

    american=False gives the European price (converges to Black-Scholes at rate
    O(1/n_steps)). exercise_every=m allows early exercise only at tree steps that
    are multiples of m (a Bermudan option). Raises ValueError if the tree has no
    valid risk-neutral probability (n_steps too small for the rate and volatility).
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    if exercise_every < 1 or int(exercise_every) != exercise_every:
        raise ValueError(f"exercise_every must be a positive integer, got {exercise_every}")

    dt = T / n_steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p_up = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p_up < 1.0:
        raise ValueError(
            f"risk-neutral probability {p_up:.4f} is outside (0, 1); increase n_steps"
        )
    disc = np.exp(-r * dt)

    def prices_at(step):
        return S0 * u ** (2 * np.arange(step + 1) - step)

    values = payoff(prices_at(n_steps), K, option_type)
    for step in range(n_steps - 1, -1, -1):
        values = disc * (p_up * values[1:] + (1.0 - p_up) * values[:-1])
        if american and step % exercise_every == 0:
            values = np.maximum(values, payoff(prices_at(step), K, option_type))
    return float(values[0])


def lsm_american_price(S0, K, T, r, sigma, n_steps, n_paths, option_type="put", q=0.0,
                       degree=3, seed=None, antithetic=False, control_variate=False):
    """Longstaff-Schwartz Monte Carlo price. Returns (price, standard_error).

    Working backwards from maturity, at each exercise date the continuation value
    of in-the-money paths is estimated by regressing the discounted future cash
    flow on a polynomial of S/K (given `degree`); the option is exercised where
    immediate payoff beats that estimate. The price is the mean present value of
    the resulting cash flows, floored at the immediate-exercise value.

    antithetic      : pair each path with its mirror (n_paths must be even).
    control_variate : use the discounted European payoff on the same paths, whose
                      expectation is the Black-Scholes price (with yield q).
    The regression and the pricing use the same paths, which adds a small upward
    in-sample bias that shrinks as n_paths grows; the exercise policy itself is
    only approximately optimal, which biases the price slightly downward.
    """
    validate_inputs(S0, K, T, r, sigma, option_type)
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    if degree < 1 or int(degree) != degree:
        raise ValueError(f"degree must be a positive integer, got {degree}")

    paths = simulate_gbm_paths(S0, T, r, sigma, n_steps, n_paths, seed, antithetic, q=q)
    step_discount = np.exp(-r * T / n_steps)

    value = payoff(paths[:, -1], K, option_type)          # present value at t_n
    for column in range(n_steps - 2, -1, -1):             # column i <-> date t_{i+1}
        value = value * step_discount                     # move value back to t_{column+1}
        prices = paths[:, column]
        exercise_now = payoff(prices, K, option_type)
        in_the_money = np.flatnonzero(exercise_now > 0)
        if in_the_money.size <= degree + 1:
            continue
        basis = np.vander(prices[in_the_money] / K, degree + 1)
        coefficients, *_ = np.linalg.lstsq(basis, value[in_the_money], rcond=None)
        continuation = basis @ coefficients
        stop = exercise_now[in_the_money] > continuation
        value[in_the_money[stop]] = exercise_now[in_the_money[stop]]
    value = value * step_discount                         # present value at t_0

    Y = value
    if antithetic:
        Y = pair_antithetic(Y)
    if control_variate:
        C = np.exp(-r * T) * payoff(paths[:, -1], K, option_type)
        if antithetic:
            C = pair_antithetic(C)
        Y = control_variate_adjust(Y, C, black_scholes_price(S0, K, T, r, sigma, option_type, q))

    price, std_error = summarise(Y)
    return max(price, float(payoff(np.array(S0), K, option_type))), std_error
