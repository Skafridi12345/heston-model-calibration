"""Tests for Heston European call pricing."""
import numpy as np
import pytest

from heston.implied_vol import black_scholes_call
from heston.pricing import _make_integration_grid, heston_call_price

PARAMS = (0.04, 1.5, 0.04, 0.5, -0.7)
S0, r, T = 100.0, 0.01, 1.0


def test_atm_price_is_positive():
    price = heston_call_price(S0, 100.0, T, r, PARAMS)
    assert price > 0.0


def test_atm_price_is_finite():
    price = heston_call_price(S0, 100.0, T, r, PARAMS)
    assert np.isfinite(price)


def test_call_above_intrinsic():
    """Call price must exceed the intrinsic value (no-arbitrage lower bound)."""
    K = 95.0
    price    = heston_call_price(S0, K, T, r, PARAMS)
    intrinsic = max(S0 - K * np.exp(-r * T), 0.0)
    assert price > intrinsic


def test_call_below_spot():
    """Call price cannot exceed the spot price."""
    price = heston_call_price(S0, 100.0, T, r, PARAMS)
    assert price < S0


def test_call_monotone_decreasing_in_strike():
    """Higher strike → lower call price."""
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    prices  = heston_call_price(S0, strikes, T, r, PARAMS)
    assert np.all(np.diff(prices) < 0.0)


def test_vectorised_matches_scalar():
    """Vectorised output must equal the scalar-loop result element-wise."""
    strikes = np.array([85.0, 95.0, 100.0, 105.0, 115.0])
    prices_vec    = heston_call_price(S0, strikes, T, r, PARAMS)
    prices_scalar = np.array([heston_call_price(S0, K, T, r, PARAMS) for K in strikes])
    np.testing.assert_allclose(prices_vec, prices_scalar, rtol=1e-12)


def test_scalar_return_type():
    """Scalar K should return a Python/NumPy scalar, not an array."""
    price = heston_call_price(S0, 100.0, T, r, PARAMS)
    assert np.ndim(price) == 0


def test_array_return_type():
    """Array K should return an array of the same length."""
    strikes = np.linspace(80, 120, 5)
    prices  = heston_call_price(S0, strikes, T, r, PARAMS)
    assert prices.shape == (5,)


def test_short_maturity_still_finite():
    price = heston_call_price(S0, 100.0, 0.01, r, PARAMS)
    assert np.isfinite(price)
    assert price > 0.0


def test_uniform_grid_includes_both_integration_endpoints():
    grid = _make_integration_grid(11, 75.0)
    assert grid[0] == 0.0
    assert grid[-1] == 75.0


@pytest.mark.parametrize(
    ("maturity", "strike", "expected"),
    [
        (0.5, 80.0, 21.15979881),
        (0.5, 100.0, 5.40916692),
        (0.5, 120.0, 0.17115860),
        (1.0, 80.0, 22.54846747),
        (1.0, 100.0, 7.60175538),
        (1.0, 120.0, 0.81872328),
        (2.0, 80.0, 24.86925377),
        (2.0, 100.0, 10.98416586),
        (2.0, 120.0, 2.91278752),
    ],
)
def test_corrected_lewis_reference_prices(maturity, strike, expected):
    """Regression values for the documented centred-CF convention."""
    price = heston_call_price(
        S0, strike, maturity, r, PARAMS, N=10_000, umax=200.0
    )
    assert price == pytest.approx(expected, abs=2e-7)


def test_black_scholes_limit_with_rates_and_dividends():
    """Nearly deterministic variance should approach Black-Scholes."""
    near_deterministic_variance = (0.04, 1.5, 0.04, 1e-4, -0.7)
    q = 0.01
    strikes = np.array([90.0, 100.0, 110.0])
    heston_prices = heston_call_price(
        S0,
        strikes,
        T,
        0.03,
        near_deterministic_variance,
        N=10_000,
        umax=200.0,
        q=q,
    )
    bs_prices = np.array(
        [black_scholes_call(S0, K, T, 0.03, 0.20, q=q) for K in strikes]
    )
    np.testing.assert_allclose(heston_prices, bs_prices, atol=3e-4, rtol=0.0)


def test_unknown_integration_method_is_rejected():
    with pytest.raises(ValueError, match="Unknown integration method"):
        heston_call_price(S0, 100.0, T, r, PARAMS, method="simpson")
