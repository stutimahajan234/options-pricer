"""Fast Monte Carlo kernels for path-dependent options (requires numba).

pip install numba     (or: pip install -e ".[fast]")

Why it is faster than the NumPy versions: each Numba kernel simulates a path,
monitors it and accumulates the payoff in a single pass, so
  * the (n_paths x n_steps) path matrix is never built (memory is O(n_paths)),
  * there are no large temporaries, and
  * paths are spread across CPU threads (parallel prange loop).

Random numbers: a counter-style generator keeps results reproducible *and
independent of the number of threads*. Every sample i gets its own stream,
seeded from a hash of (seed, i), driven by splitmix64 and converted to normals
with the Marsaglia polar method (faster than Box-Muller because it avoids
trigonometric calls). That generator is not NumPy's, so fast and NumPy prices agree
statistically (within Monte Carlo error), not bit for bit.
"""
import numpy as np

try:
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover
    raise ImportError("pricer.fast needs numba: pip install numba") from exc

from .asian import geometric_asian_price
from .barrier import BARRIER_TYPES, _validate_barrier
from .black_scholes import black_scholes_price
from .estimators import control_variate_adjust, summarise
from .validation import validate_inputs

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_INV_2_53 = 1.0 / 9007199254740992.0


@njit(cache=True, inline="always")
def _mix(z):
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    return z ^ (z >> np.uint64(31))


@njit(cache=True, inline="always")
def _init_state(seed, i):
    """Independent stream start for sample i: hash of the seed and the sample index."""
    base = _mix(np.uint64(seed) + _GOLDEN)
    return _mix(base ^ ((np.uint64(i) + np.uint64(1)) * _GOLDEN))


@njit(cache=True, inline="always")
def _uniform(state):
    """Next uniform in the open interval (0, 1) from splitmix64."""
    state = state + _GOLDEN
    z = _mix(state)
    return state, ((z >> np.uint64(11)) + 0.5) * _INV_2_53


@njit(cache=True, inline="always")
def _normal_pair(state):
    """Marsaglia polar method: two independent standard normals without trig calls."""
    while True:
        state, u1 = _uniform(state)
        state, u2 = _uniform(state)
        x = 2.0 * u1 - 1.0
        y = 2.0 * u2 - 1.0
        s = x * x + y * y
        if 0.0 < s < 1.0:
            break
    scale = np.sqrt(-2.0 * np.log(s) / s)
    return state, x * scale, y * scale


@njit(cache=True, inline="always")
def _payoff(x, K, is_call):
    return max(x - K, 0.0) if is_call else max(K - x, 0.0)


@njit(cache=True)
def _normals_kernel(seed, n_samples, n_per_sample, out):
    """Fill `out` with normals exactly as the pricing kernels draw them."""
    for i in prange(n_samples):
        state = _init_state(seed, i)
        spare = 0.0
        has_spare = False
        for t in range(n_per_sample):
            if has_spare:
                z = spare
                has_spare = False
            else:
                state, z, spare = _normal_pair(state)
                has_spare = True
            out[i, t] = z


@njit(parallel=True, cache=True)
def _asian_kernel(S0, K, T, r, sigma, n_steps, n_samples, is_call, seed, antithetic, Y, C):
    dt = T / n_steps
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * np.sqrt(dt)
    disc = np.exp(-r * T)
    log_S0 = np.log(S0)
    for i in prange(n_samples):
        state = _init_state(seed, i)
        log_a = log_S0
        log_b = log_S0
        sum_a = 0.0
        sum_b = 0.0
        logsum_a = 0.0
        logsum_b = 0.0
        spare = 0.0
        has_spare = False
        for t in range(n_steps):
            if has_spare:
                z = spare
                has_spare = False
            else:
                state, z, spare = _normal_pair(state)
                has_spare = True
            log_a += drift + vol * z
            sum_a += np.exp(log_a)
            logsum_a += log_a
            if antithetic:
                log_b += drift - vol * z
                sum_b += np.exp(log_b)
                logsum_b += log_b
        arith = _payoff(sum_a / n_steps, K, is_call)
        geom = _payoff(np.exp(logsum_a / n_steps), K, is_call)
        if antithetic:
            arith = 0.5 * (arith + _payoff(sum_b / n_steps, K, is_call))
            geom = 0.5 * (geom + _payoff(np.exp(logsum_b / n_steps), K, is_call))
        Y[i] = disc * arith
        C[i] = disc * geom


@njit(parallel=True, cache=True)
def _barrier_kernel(S0, K, H, T, r, sigma, n_steps, n_samples, is_call, is_down, is_in,
                    seed, antithetic, Y, C):
    dt = T / n_steps
    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * np.sqrt(dt)
    disc = np.exp(-r * T)
    log_S0 = np.log(S0)
    for i in prange(n_samples):
        state = _init_state(seed, i)
        log_a = log_S0
        log_b = log_S0
        touched_a = False
        touched_b = False
        spare = 0.0
        has_spare = False
        for t in range(n_steps):
            if has_spare:
                z = spare
                has_spare = False
            else:
                state, z, spare = _normal_pair(state)
                has_spare = True
            log_a += drift + vol * z
            s_a = np.exp(log_a)
            if (is_down and s_a <= H) or ((not is_down) and s_a >= H):
                touched_a = True
            if antithetic:
                log_b += drift - vol * z
                s_b = np.exp(log_b)
                if (is_down and s_b <= H) or ((not is_down) and s_b >= H):
                    touched_b = True
        vanilla_a = _payoff(np.exp(log_a), K, is_call)
        alive_a = touched_a if is_in else (not touched_a)
        value = vanilla_a if alive_a else 0.0
        vanilla = vanilla_a
        if antithetic:
            vanilla_b = _payoff(np.exp(log_b), K, is_call)
            alive_b = touched_b if is_in else (not touched_b)
            value = 0.5 * (value + (vanilla_b if alive_b else 0.0))
            vanilla = 0.5 * (vanilla + vanilla_b)
        Y[i] = disc * value
        C[i] = disc * vanilla


def _check_paths(n_paths, antithetic):
    if n_paths < 2:
        raise ValueError(f"n_paths must be at least 2, got {n_paths}")
    if antithetic and n_paths % 2 != 0:
        raise ValueError("n_paths must be even when antithetic=True")
    return n_paths // 2 if antithetic else n_paths


def normal_samples(n_samples, n_per_sample, seed=0):
    """The kernels' normal generator, exposed so its statistics can be tested."""
    out = np.empty((n_samples, n_per_sample))
    _normals_kernel(int(seed), n_samples, n_per_sample, out)
    return out


def asian_price_fast(S0, K, T, r, sigma, n_steps, n_paths, option_type="call", seed=0,
                     antithetic=False, control_variate=False):
    """Numba version of pricer.asian_price_mc. Returns (price, standard_error)."""
    validate_inputs(S0, K, T, r, sigma, option_type)
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    n_samples = _check_paths(n_paths, antithetic)

    Y = np.empty(n_samples)
    C = np.empty(n_samples)
    _asian_kernel(float(S0), float(K), float(T), float(r), float(sigma), int(n_steps),
                  n_samples, option_type == "call", int(seed), antithetic, Y, C)
    if control_variate:
        Y = control_variate_adjust(
            Y, C, geometric_asian_price(S0, K, T, r, sigma, n_steps, option_type)
        )
    return summarise(Y)


def barrier_price_fast(S0, K, H, T, r, sigma, n_steps, n_paths, barrier_type,
                       option_type="call", seed=0, antithetic=False, control_variate=False):
    """Numba version of pricer.barrier_price_mc. Returns (price, standard_error)."""
    validate_inputs(S0, K, T, r, sigma, option_type)
    _validate_barrier(S0, H, barrier_type)
    if n_steps < 1:
        raise ValueError(f"n_steps must be at least 1, got {n_steps}")
    n_samples = _check_paths(n_paths, antithetic)

    Y = np.empty(n_samples)
    C = np.empty(n_samples)
    _barrier_kernel(float(S0), float(K), float(H), float(T), float(r), float(sigma),
                    int(n_steps), n_samples, option_type == "call",
                    barrier_type.startswith("down"), barrier_type.endswith("-in"),
                    int(seed), antithetic, Y, C)
    if control_variate:
        Y = control_variate_adjust(Y, C, black_scholes_price(S0, K, T, r, sigma, option_type))
    return summarise(Y)
