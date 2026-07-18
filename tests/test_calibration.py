"""Tests for calibration objective, scipy backend, LM, and multi-start."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from heston.calibration import (
    calibrate_scipy,
    jacobian_analytic,
    jacobian_cs,
    levenberg_marquardt,
    multistart_calibrate,
    objective,
)
from heston.implied_vol import (
    black_scholes_call,
    black_scholes_vega,
    implied_vol_call,
)
from heston.pricing import heston_call_price

TRUE_PARAMS = (0.04, 1.5, 0.04, 0.5, -0.7)
S0, r = 100.0, 0.01

BOUNDS = np.array([
    [1e-4, 1.0],
    [0.01, 5.0],
    [1e-4, 1.0],
    [0.01, 2.0],
    [-0.99, 0.99],
])


def _make_data(params=TRUE_PARAMS, strikes=None, T=1.0):
    if strikes is None:
        strikes = [90.0, 95.0, 100.0, 105.0, 110.0]
    data = []
    for K in strikes:
        price = heston_call_price(S0, K, T, r, params)
        iv    = implied_vol_call(S0, K, T, r, price)
        d1    = (np.log(S0 / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
        vega  = S0 * norm.pdf(d1) * np.sqrt(T)
        data.append((float(K), float(T), float(iv), float(vega)))
    return data


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def test_objective_returns_finite_array():
    data = _make_data()
    res  = objective(np.array(TRUE_PARAMS), data, S0, r)
    assert res.shape == (len(data),)
    assert np.all(np.isfinite(res))


def test_objective_near_zero_at_ground_truth():
    """Residuals should be essentially zero at the true parameters."""
    data = _make_data()
    res  = objective(np.array(TRUE_PARAMS), data, S0, r)
    assert np.max(np.abs(res)) < 1e-4


def test_price_over_vega_objective_uses_exactly_one_vega_conversion():
    K, T, iv_mkt, vega = _make_data(strikes=[100.0])[0]
    params = np.array([0.05, 1.25, 0.045, 0.60, -0.55])
    model_price = heston_call_price(S0, K, T, r, params)
    market_price = black_scholes_call(S0, K, T, r, iv_mkt)
    expected = (model_price - market_price) / vega
    actual = objective(params, [(K, T, iv_mkt, vega)], S0, r)
    assert actual[0] == pytest.approx(expected, rel=1e-12)


def test_direct_iv_objective_is_model_iv_minus_market_iv():
    K, T, iv_mkt, vega = _make_data(strikes=[105.0])[0]
    params = np.array([0.05, 1.25, 0.045, 0.60, -0.55])
    model_price = heston_call_price(S0, K, T, r, params)
    expected = implied_vol_call(S0, K, T, r, model_price) - iv_mkt
    actual = objective(
        params,
        [(K, T, iv_mkt, vega)],
        S0,
        r,
        objective_kind="iv",
    )
    assert actual[0] == pytest.approx(expected, rel=1e-12)


def test_objective_handles_nan_iv_gracefully():
    """Bad pricing should give penalty=1.0, not raise."""
    # Extremely OTM strike almost guaranteed to fail IV inversion
    bad_data = [(300.0, 1.0, 0.30, 0.01)]
    res = objective(np.array(TRUE_PARAMS), bad_data, S0, r)
    assert np.isfinite(res[0])


# ---------------------------------------------------------------------------
# scipy backend
# ---------------------------------------------------------------------------

def test_calibrate_scipy_returns_dict_keys():
    data   = _make_data()
    p0     = np.array([0.06, 1.0, 0.06, 0.4, -0.5])
    result = calibrate_scipy(p0, data, S0, r, BOUNDS)
    for key in ("params", "cost", "residuals", "nfev", "success", "runtime"):
        assert key in result


def test_calibrate_scipy_params_in_bounds():
    data   = _make_data()
    p0     = np.array([0.06, 1.0, 0.06, 0.4, -0.5])
    result = calibrate_scipy(p0, data, S0, r, BOUNDS)
    params = result["params"]
    assert np.all(params >= BOUNDS[:, 0] - 1e-10)
    assert np.all(params <= BOUNDS[:, 1] + 1e-10)


def test_calibrate_scipy_low_surface_rmse():
    """On noise-free synthetic data the surface RMSE should be < 1 vol point."""
    strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0]
    data    = _make_data(strikes=strikes)
    p0      = np.array([0.06, 1.0, 0.06, 0.4, -0.5])
    result  = calibrate_scipy(p0, data, S0, r, BOUNDS)
    params  = result["params"]

    errs = []
    for K, T, iv_mkt, _ in data:
        price  = heston_call_price(S0, K, T, r, params)
        iv_mod = implied_vol_call(S0, K, T, r, price)
        if not np.isnan(iv_mod):
            errs.append(iv_mod - iv_mkt)

    rmse = float(np.sqrt(np.mean(np.array(errs) ** 2)))
    assert rmse < 0.01, f"RMSE = {rmse:.4f} exceeds 1 vol point"


# ---------------------------------------------------------------------------
# Levenberg–Marquardt (reference backend)
# ---------------------------------------------------------------------------

def test_lm_returns_ndarray_shape():
    data   = _make_data()
    p0     = np.array([0.06, 1.0, 0.06, 0.4, -0.5])
    params = levenberg_marquardt(p0, data, S0, r, BOUNDS)
    assert isinstance(params, np.ndarray)
    assert params.shape == (5,)


def test_lm_params_in_bounds():
    data   = _make_data()
    p0     = np.array([0.06, 1.0, 0.06, 0.4, -0.5])
    params = levenberg_marquardt(p0, data, S0, r, BOUNDS)
    assert np.all(params >= BOUNDS[:, 0] - 1e-10)
    assert np.all(params <= BOUNDS[:, 1] + 1e-10)


# ---------------------------------------------------------------------------
# Multi-start
# ---------------------------------------------------------------------------

def test_multistart_returns_correct_number_of_results():
    data = _make_data()
    _, all_results = multistart_calibrate(data, S0, r, BOUNDS, n_starts=3, seed=42)
    assert len(all_results) == 3


def test_multistart_best_has_minimum_cost():
    data = _make_data()
    best, all_results = multistart_calibrate(data, S0, r, BOUNDS, n_starts=4, seed=0)
    finite_costs = [res["cost"] for res in all_results if np.isfinite(res["cost"])]
    if finite_costs:
        assert best["cost"] <= min(finite_costs) + 1e-12


def test_multistart_reproducible():
    """Same seed must produce identical results across two calls."""
    data = _make_data()
    best1, _ = multistart_calibrate(data, S0, r, BOUNDS, n_starts=2, seed=99)
    best2, _ = multistart_calibrate(data, S0, r, BOUNDS, n_starts=2, seed=99)
    np.testing.assert_array_equal(best1["params"], best2["params"])


# ---------------------------------------------------------------------------
# Analytic Jacobian
# ---------------------------------------------------------------------------

def test_jacobian_analytic_shape():
    data = _make_data()
    J = jacobian_analytic(np.array(TRUE_PARAMS), data, S0, r)
    assert J.shape == (len(data), 5)
    assert np.all(np.isfinite(J))


def test_jacobian_analytic_matches_fd():
    """Analytic Jacobian must agree with central-FD Jacobian to within 0.5%."""
    data   = _make_data(strikes=[90.0, 95.0, 100.0, 105.0, 110.0])
    params = np.array(TRUE_PARAMS)

    J_an = jacobian_analytic(params, data, S0, r)

    # Central-FD Jacobian of the residual objective
    h   = 1e-5
    m, n = len(data), 5
    J_fd = np.zeros((m, n))
    for j in range(n):
        e         = np.zeros(n)
        e[j]      = h
        J_fd[:, j] = (objective(params + e, data, S0, r)
                      - objective(params - e, data, S0, r)) / (2.0 * h)

    # Relative error (normalised by max(|J_fd|, 1e-10) to handle near-zero entries)
    scale   = np.maximum(np.abs(J_fd), 1e-10)
    rel_err = np.abs(J_an - J_fd) / scale
    assert np.max(rel_err) < 0.005, (
        f"Max relative error between analytic and FD Jacobians = {np.max(rel_err):.2e}"
    )


@pytest.mark.parametrize("objective_kind", ["price_over_vega", "iv"])
def test_jacobian_analytic_matches_fd_away_from_optimum(objective_kind):
    """The chain rule must also hold where model vega differs from market vega."""
    q = 0.005
    data = []
    for T in (0.5, 1.0):
        for K in (90.0, 100.0, 110.0):
            market_price = heston_call_price(S0, K, T, r, TRUE_PARAMS, q=q)
            market_iv = implied_vol_call(S0, K, T, r, market_price, q=q)
            market_vega = black_scholes_vega(
                S0, K, T, r, market_iv, q=q
            )
            data.append((K, T, market_iv, market_vega))

    params = np.array([0.05, 1.25, 0.045, 0.60, -0.55])
    J_an = jacobian_analytic(
        params, data, S0, r, q=q, objective_kind=objective_kind
    )

    h = 1e-5
    J_fd = np.empty_like(J_an)
    for j in range(5):
        e = np.zeros(5)
        e[j] = h
        J_fd[:, j] = (
            objective(
                params + e,
                data,
                S0,
                r,
                q=q,
                objective_kind=objective_kind,
            )
            - objective(
                params - e,
                data,
                S0,
                r,
                q=q,
                objective_kind=objective_kind,
            )
        ) / (2.0 * h)

    np.testing.assert_allclose(J_an, J_fd, rtol=5e-5, atol=5e-7)


def test_complex_step_jacobian_is_explicitly_rejected():
    with pytest.raises(NotImplementedError, match="invalid"):
        jacobian_cs(np.array(TRUE_PARAMS), _make_data(), S0, r)


def test_scipy_complex_step_option_is_explicitly_rejected():
    with pytest.raises(ValueError, match="invalid"):
        calibrate_scipy(
            np.array(TRUE_PARAMS),
            _make_data(),
            S0,
            r,
            BOUNDS,
            jac="cs",
        )


def test_calibrate_scipy_analytic_jac_converges():
    """calibrate_scipy with jac='analytic' should reach low cost on synthetic data."""
    strikes = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
    data    = _make_data(strikes=strikes)
    p0      = np.array([0.06, 1.0, 0.06, 0.4, -0.5])
    result  = calibrate_scipy(p0, data, S0, r, BOUNDS, jac="analytic")
    assert result["success"], f"Optimiser did not converge: {result['message']}"
    assert result["cost"] < 1e-8, f"Final cost {result['cost']:.2e} exceeds threshold"
