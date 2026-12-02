import math

import numpy as np
import pytest

from pricer import (
    convergence_study,
    fit_loglog_slope,
    standard_products,
    variance_study,
)
from pricer.analysis import METHODS

N_PATHS = 20_000
PRODUCTS = standard_products(asian_steps=12, barrier_steps=12)


@pytest.fixture(scope="module")
def rows():
    return variance_study(PRODUCTS, n_paths=N_PATHS, seed=42, repeats=1, target_se=0.01)


def _by_product(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["product"], {})[row["method"]] = row
    return grouped


def test_every_product_has_every_method(rows):
    grouped = _by_product(rows)
    assert len(grouped) == 3
    assert len(rows) == 3 * len(METHODS)
    for methods in grouped.values():
        assert set(methods) == set(METHODS)


def test_plain_method_is_the_baseline(rows):
    for methods in _by_product(rows).values():
        assert methods["plain"]["variance_reduction"] == pytest.approx(1.0)
        assert methods["plain"]["efficiency"] == pytest.approx(1.0)


def test_derived_columns_follow_their_definitions(rows):
    target = 0.01
    for methods in _by_product(rows).values():
        se_plain = methods["plain"]["se"]
        t_plain = methods["plain"]["seconds"]
        for row in methods.values():
            assert row["variance_reduction"] == pytest.approx((se_plain / row["se"]) ** 2)
            assert row["efficiency"] == pytest.approx(
                (se_plain**2 * t_plain) / (row["se"] ** 2 * row["seconds"])
            )
            assert row["paths_for_target_se"] == math.ceil(N_PATHS * (row["se"] / target) ** 2)
            assert row["seconds"] > 0


def test_all_methods_agree_on_the_price(rows):
    for methods in _by_product(rows).values():
        plain = methods["plain"]
        for row in methods.values():
            assert abs(row["price"] - plain["price"]) < 4 * math.hypot(plain["se"], row["se"])


def test_variance_reduction_is_substantial_where_expected(rows):
    grouped = _by_product(rows)
    european = grouped["European call"]
    asian = grouped["Asian call (12 dates)"]
    barrier = grouped["Down-and-out call (H=90)"]
    assert european["both"]["variance_reduction"] > european["control_variate"]["variance_reduction"] > 2
    assert asian["control_variate"]["variance_reduction"] > 100
    assert barrier["control_variate"]["variance_reduction"] > 2
    assert asian["antithetic"]["variance_reduction"] > 1.2


def test_study_is_reproducible_apart_from_timing():
    a = variance_study(PRODUCTS, n_paths=4_000, seed=7, repeats=1)
    b = variance_study(PRODUCTS, n_paths=4_000, seed=7, repeats=1)
    for x, y in zip(a, b):
        assert (x["product"], x["method"], x["price"], x["se"]) == (
            y["product"], y["method"], y["price"], y["se"]
        )


def test_every_method_converges_at_the_one_over_root_n_rate():
    sizes = [2_000, 8_000, 32_000, 128_000]
    study = convergence_study(PRODUCTS["Asian call (12 dates)"], sizes, seed=3)
    assert set(study) == set(METHODS)
    for ses in study.values():
        assert ses == sorted(ses, reverse=True)
        assert fit_loglog_slope(sizes, ses) == pytest.approx(-0.5, abs=0.06)


def test_fit_loglog_slope_recovers_known_exponents():
    sizes = np.array([1_000, 4_000, 16_000, 64_000])
    assert fit_loglog_slope(sizes, 3.0 / np.sqrt(sizes)) == pytest.approx(-0.5, abs=1e-12)
    assert fit_loglog_slope(sizes, 2.0 / sizes) == pytest.approx(-1.0, abs=1e-12)


@pytest.mark.parametrize("bad", [dict(n_paths=3), dict(n_paths=1001), dict(repeats=0), dict(target_se=0)])
def test_variance_study_rejects_bad_arguments(bad):
    with pytest.raises(ValueError):
        variance_study(PRODUCTS, **{"n_paths": 1000, "repeats": 1, **bad})


def test_convergence_study_rejects_bad_arguments():
    run = PRODUCTS["European call"]
    with pytest.raises(ValueError):
        convergence_study(run, [1001])
    with pytest.raises(ValueError):
        convergence_study(run, [1000], methods=("magic",))
