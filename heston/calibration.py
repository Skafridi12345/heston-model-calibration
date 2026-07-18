"""Heston model calibration via constrained nonlinear least squares.

Optimisation backends
---------------------
``calibrate_scipy``
    ``scipy.optimize.least_squares`` (TRF algorithm).  **Recommended default.**
    Supports multiple Jacobian options:
    - ``jac='3-point'``  — scipy central finite differences (default)
    - ``jac='analytic'`` — analytic differentiation through the CF followed by
                           the same numerical quadrature used for prices

``levenberg_marquardt``
    Hand-rolled Levenberg–Marquardt loop.  Retained for reference and
    pedagogical comparison.

Multi-start
-----------
``multistart_calibrate``
    Sequential multi-start with reproducible random seeds.

``multistart_calibrate_parallel``
    Parallel multi-start using ``concurrent.futures.ProcessPoolExecutor``.
    Requires the caller to be guarded by ``if __name__ == '__main__':``
    on Windows (spawn semantics).

Jacobians
---------
``jacobian_analytic``
    Quadrature-consistent analytic Jacobian computed by differentiating through
    the Riccati-ODE intermediates.  Computes ``∂C/∂θⱼ`` via the Lewis integral
    with the CF gradient supplied by :func:`~heston.cf.heston_cf_and_grads`.
    No finite-difference evaluations.  CF evaluated once per unique maturity
    across all strikes.

``jacobian``
    Central finite-difference Jacobian (legacy, used by ``levenberg_marquardt``).

Objective
---------
The default is a vega-normalised price residual::

    rᵢ(θ) = (C_model(Kᵢ, Tᵢ; θ) − C_mktᵢ) / vega_mktᵢ

Chain rule for Jacobian::

    ∂rᵢ/∂θⱼ = (1/vega_mktᵢ) · ∂C_Heston(Kᵢ,Tᵢ;θ)/∂θⱼ

Direct implied-volatility residuals are also supported.  Their exact Jacobian
uses the current model vega, not market vega.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from .cf import heston_cf_and_grads
from .implied_vol import (
    black_scholes_call,
    black_scholes_vega,
    implied_vol_call,
)
from .pricing import _make_integration_grid, _trapezoid, heston_call_price
from .utils import enforce_bounds

logger = logging.getLogger(__name__)

# Default parameter bounds: (v0, kappa, theta, sigma, rho)
DEFAULT_BOUNDS: NDArray = np.array([
    [1e-4, 1.0],    # v0    — initial variance
    [0.01, 10.0],   # kappa — mean-reversion speed
    [1e-4, 1.0],    # theta — long-run variance
    [0.01, 2.0],    # sigma — vol of vol
    [-0.99, 0.99],  # rho   — spot–variance correlation
], dtype=float)


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def objective(
    params: NDArray,
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    q: float = 0.0,
    objective_kind: str = "price_over_vega",
    vega_floor: float = 1e-8,
) -> NDArray:
    """Calibration residual vector with an explicit unit convention.

    Parameters
    ----------
    params : np.ndarray
        ``(v0, kappa, theta, sigma, rho)``.
    data : list of (K, T, iv_mkt, vega)
        Market data tuples.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    q : float
        Continuous dividend yield (default 0).
    objective_kind : {"price_over_vega", "iv"}
        ``"price_over_vega"`` reconstructs the market price from its quoted
        IV and divides price error once by fixed market vega. ``"iv"`` uses
        the direct model-minus-market implied-volatility difference.
    vega_floor : float
        Positive floor used only to prevent division by a zero market vega.

    Returns
    -------
    np.ndarray, shape (m,)
        Residuals in decimal-volatility units under either convention.
    """
    if objective_kind not in {"price_over_vega", "iv"}:
        raise ValueError("objective_kind must be 'price_over_vega' or 'iv'")
    if vega_floor <= 0.0:
        raise ValueError("vega_floor must be positive")

    res = []
    for K, T, iv_mkt, vega in data:
        price = heston_call_price(S0, K, T, r, params, q=q)
        market_vega = max(abs(float(vega)), vega_floor)

        if objective_kind == "price_over_vega":
            market_price = black_scholes_call(S0, K, T, r, iv_mkt, q=q)
            res.append((price - market_price) / market_vega)
        else:
            iv_model = implied_vol_call(S0, K, T, r, price, q=q)
            if np.isfinite(iv_model):
                res.append(iv_model - iv_mkt)
                continue

            # Continue the IV residual linearly beyond the inversion bracket.
            # At each endpoint the value matches (sigma_endpoint - iv_mkt);
            # outside it, a price-distance term preserves a direction back
            # toward the bracket.  This avoids a flat constant penalty.
            sigma_lo, sigma_hi = 1e-8, 5.0
            price_lo = black_scholes_call(
                S0, K, T, r, sigma_lo, q=q
            )
            price_hi = black_scholes_call(
                S0, K, T, r, sigma_hi, q=q
            )
            if price <= price_lo:
                res.append(
                    sigma_lo - iv_mkt + (price - price_lo) / market_vega
                )
            else:
                res.append(
                    sigma_hi - iv_mkt + (price - price_hi) / market_vega
                )
    return np.array(res, dtype=float)


# ---------------------------------------------------------------------------
# Complex-step Jacobian
# ---------------------------------------------------------------------------

def jacobian_cs(
    params: NDArray,
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    h: float = 1e-200,
) -> NDArray:
    """Reject the invalid complex-step shortcut for the Lewis integral.

    The function remains importable so older callers receive a precise error
    instead of silently obtaining derivatives of the wrong quantity.
    """
    raise NotImplementedError(
        "jacobian_cs is invalid for the complex Lewis integral; "
        "use jacobian_analytic or central finite differences"
    )


# ---------------------------------------------------------------------------
# Analytic Jacobian
# ---------------------------------------------------------------------------

def jacobian_analytic(
    params: NDArray,
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    N: int = 2000,
    umax: float = 100.0,
    q: float = 0.0,
    objective_kind: str = "price_over_vega",
    vega_floor: float = 1e-8,
) -> NDArray:
    """Quadrature-consistent Jacobian via analytic CF differentiation.

    First computes the Heston price gradient::

        ∂C/∂θⱼ = −c · ∫ Re[(∂φ/∂θⱼ)/(u²+¼) · exp(−iuk)] du

    is evaluated with the analytic CF gradient from
    :func:`~heston.cf.heston_cf_and_grads`.  The characteristic function is
    evaluated **once per unique maturity** across all strikes, so the cost
    per Jacobian evaluation is O(unique_T × N) CF evaluations.

    Parameters
    ----------
    params : np.ndarray, shape (5,)
        ``(v0, kappa, theta, sigma, rho)``.
    data : list of (K, T, iv_mkt, vega)
        Market data tuples.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    N : int
        Trapezoidal integration nodes (default 2000).
    umax : float
        Upper integration bound (default 100.0).
    q : float
        Continuous dividend yield (default 0).
    objective_kind : {"price_over_vega", "iv"}
        Must match the residual convention passed to :func:`objective`.
    vega_floor : float
        Positive denominator floor.

    Returns
    -------
    np.ndarray, shape (m, 5)
        Jacobian matrix with column order matching ``params``:
        (v0, kappa, theta, sigma, rho).
    """
    if objective_kind not in {"price_over_vega", "iv"}:
        raise ValueError("objective_kind must be 'price_over_vega' or 'iv'")
    if vega_floor <= 0.0:
        raise ValueError("vega_floor must be positive")

    u     = _make_integration_grid(N, umax)   # shape (N,)
    denom = u**2 + 0.25                        # shape (N,)

    m = len(data)
    J = np.zeros((m, 5), dtype=float)

    # Group row indices by maturity so the CF is evaluated once per unique T
    T_to_indices: dict[float, list[int]] = {}
    for i, (_, T_val, _, _) in enumerate(data):
        T_to_indices.setdefault(T_val, []).append(i)

    for T_val, indices in T_to_indices.items():
        _phi, dphi_dv0, dphi_dk, dphi_dt, dphi_ds, dphi_dr = heston_cf_and_grads(
            u - 0.5j, T_val, params
        )
        # Pre-divide each gradient by the denominator (u² + ¼)
        kernels = [g / denom for g in (dphi_dv0, dphi_dk, dphi_dt, dphi_ds, dphi_dr)]

        for i in indices:
            K, _, _, market_vega_raw = data[i]
            market_vega = max(abs(float(market_vega_raw)), vega_floor)
            forward = S0 * np.exp((r - q) * T_val)
            c = (
                np.sqrt(S0 * K)
                * np.exp(-0.5 * (r + q) * T_val)
                / np.pi
            )
            log_mk  = np.log(K / forward)
            exp_iuk = np.exp(-1j * u * log_mk)   # shape (N,)

            price_grads = np.empty(5, dtype=float)
            for j, kernel in enumerate(kernels):
                integrand = np.real(kernel * exp_iuk)
                price_grads[j] = -c * _trapezoid(integrand, u)

            if objective_kind == "price_over_vega":
                denominator = market_vega
            else:
                price = heston_call_price(
                    S0, K, T_val, r, params, N=N, umax=umax, q=q
                )
                iv_model = implied_vol_call(S0, K, T_val, r, price, q=q)
                model_vega = black_scholes_vega(
                    S0, K, T_val, r, iv_model, q=q
                )
                denominator = (
                    max(abs(float(model_vega)), vega_floor)
                    if np.isfinite(model_vega)
                    else market_vega
                )

            J[i, :] = price_grads / denominator

    return J


# ---------------------------------------------------------------------------
# scipy.optimize.least_squares backend (recommended)
# ---------------------------------------------------------------------------

def calibrate_scipy(
    params0: NDArray | tuple,
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    bounds: NDArray,
    method: str = "trf",
    max_nfev: int = 5000,
    gtol: float = 1e-8,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    jac: str = "3-point",
    q: float = 0.0,
    objective_kind: str = "price_over_vega",
    x_scale: str | NDArray = "jac",
) -> dict[str, Any]:
    """Calibrate Heston parameters using ``scipy.optimize.least_squares``.

    Parameters
    ----------
    params0 : array_like
        Initial guess ``(v0, kappa, theta, sigma, rho)``.
    data : list of (K, T, iv_mkt, vega)
        Market data.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    bounds : np.ndarray, shape (5, 2)
        Parameter bounds ``[[lo, hi], ...]``.
    method : str
        Optimisation algorithm: ``'trf'`` (default), ``'dogbox'``.
    max_nfev : int
        Maximum objective evaluations.
    gtol, ftol, xtol : float
        Convergence tolerances.
    jac : str
        Jacobian strategy:

        - ``'3-point'`` (default) — scipy central finite differences
        - ``'2-point'``           — scipy forward finite differences
        - ``'analytic'``          — analytic differentiation through the CF
                                   (:func:`jacobian_analytic`), followed by the
                                   same numerical quadrature used for prices
    q : float
        Continuous dividend yield (default 0).
    objective_kind : {"price_over_vega", "iv"}
        Residual convention supplied consistently to the objective and
        analytic Jacobian.
    x_scale : str or array_like
        Parameter scaling passed to SciPy. ``"jac"`` updates scales from
        Jacobian column norms.

    Returns
    -------
    dict with keys
        ``params``    : calibrated parameter array (shape (5,))
        ``cost``      : 0.5 · Σ residuals²
        ``residuals`` : final residual vector
        ``nfev``      : number of objective evaluations
        ``success``   : bool
        ``message``   : solver status
        ``runtime``   : wall-clock time in seconds
        ``jac_method``: Jacobian strategy used
        ``optimality``: final first-order optimality measure
        ``active_mask``: indicators of active lower/upper bounds
    """
    p0 = np.array(params0, dtype=float)
    lo = bounds[:, 0]
    hi = bounds[:, 1]

    # Build Jacobian argument for least_squares
    if jac == "analytic":
        def jac_arg(p):
            return jacobian_analytic(
                p, data, S0, r, q=q, objective_kind=objective_kind
            )
    elif jac == "cs":
        raise ValueError(
            "jac='cs' is invalid for this Lewis representation; "
            "use 'analytic', '3-point', or '2-point'"
        )
    else:
        jac_arg = jac

    t0     = time.perf_counter()
    result = least_squares(
        lambda p: objective(
            p, data, S0, r, q=q, objective_kind=objective_kind
        ),
        x0=p0,
        bounds=(lo, hi),
        method=method,
        jac=jac_arg,
        max_nfev=max_nfev,
        gtol=gtol,
        ftol=ftol,
        xtol=xtol,
        x_scale=x_scale,
    )
    elapsed = time.perf_counter() - t0

    logger.debug(
        "calibrate_scipy [jac=%s]: cost=%.4e  nfev=%d  converged=%s",
        jac, result.cost, result.nfev, result.success,
    )

    return {
        "params":     result.x,
        "cost":       float(result.cost),
        "residuals":  result.fun,
        "nfev":       result.nfev,
        "njev":       result.njev,
        "success":    result.success,
        "status":     result.status,
        "message":    result.message,
        "runtime":    elapsed,
        "jac_method": jac,
        "objective_kind": objective_kind,
        "optimality": float(result.optimality),
        "active_mask": result.active_mask,
    }


# ---------------------------------------------------------------------------
# Sequential multi-start
# ---------------------------------------------------------------------------

def multistart_calibrate(
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    bounds: NDArray,
    n_starts: int = 10,
    seed: int = 42,
    backend: str = "scipy",
    **backend_kwargs: Any,
) -> tuple[dict, list[dict]]:
    """Multi-start calibration with reproducible random initial guesses.

    Parameters
    ----------
    data : list of (K, T, iv_mkt, vega)
    S0, r : float
    bounds : np.ndarray, shape (5, 2)
    n_starts : int
        Number of random starting points (default 10).
    seed : int
        Random seed (default 42).
    backend : str
        ``'scipy'`` (recommended) or ``'lm'``.
    **backend_kwargs
        Forwarded to the backend.

    Returns
    -------
    best : dict
        Lowest-cost result.
    all_results : list of dict
        One dict per start.
    """
    rng   = np.random.default_rng(seed)
    lo    = bounds[:, 0]
    hi    = bounds[:, 1]
    n_dim = len(lo)

    all_results: list[dict] = []
    best: dict = {"cost": np.inf}

    for i in range(n_starts):
        p0 = lo + rng.random(n_dim) * (hi - lo)

        try:
            if backend == "scipy":
                res = calibrate_scipy(p0, data, S0, r, bounds, **backend_kwargs)
            else:
                t0     = time.perf_counter()
                params = levenberg_marquardt(p0, data, S0, r, bounds, **backend_kwargs)
                resid  = objective(
                    params,
                    data,
                    S0,
                    r,
                    q=backend_kwargs.get("q", 0.0),
                    objective_kind=backend_kwargs.get(
                        "objective_kind", "price_over_vega"
                    ),
                )
                res    = {
                    "params":     params,
                    "cost":       float(0.5 * np.sum(resid**2)),
                    "residuals":  resid,
                    "nfev":       None,
                    "success":    True,
                    "message":    "LM finished",
                    "runtime":    time.perf_counter() - t0,
                    "jac_method": "fd",
                }
        except Exception as exc:
            logger.warning("Start %d failed: %s", i + 1, exc)
            res = {
                "params":     None,
                "cost":       np.inf,
                "residuals":  None,
                "nfev":       None,
                "success":    False,
                "message":    str(exc),
                "runtime":    0.0,
                "jac_method": "---",
            }

        res["start"] = i + 1
        all_results.append(res)

        if res["cost"] < best["cost"]:
            best = res

        logger.info(
            "Start %d/%d — cost=%.4e  converged=%s",
            i + 1, n_starts, res["cost"], res["success"],
        )

    return best, all_results


# ---------------------------------------------------------------------------
# Module-level worker (must be at module scope for ProcessPoolExecutor pickling)
# ---------------------------------------------------------------------------

def _calibration_worker(
    args: tuple,
) -> dict:
    """Single calibration run — module-level for ProcessPoolExecutor pickling."""
    i, p0, data, S0, r, bounds, kwargs = args
    try:
        res = calibrate_scipy(p0, data, S0, r, bounds, **kwargs)
    except Exception as exc:
        res = {
            "params":     None,
            "cost":       np.inf,
            "residuals":  None,
            "nfev":       None,
            "success":    False,
            "message":    str(exc),
            "runtime":    0.0,
            "jac_method": "---",
        }
    res["start"] = i + 1
    return res


# ---------------------------------------------------------------------------
# Parallel multi-start
# ---------------------------------------------------------------------------

def multistart_calibrate_parallel(
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    bounds: NDArray,
    n_starts: int = 10,
    seed: int = 42,
    max_workers: int | None = None,
    **calibrate_kwargs: Any,
) -> tuple[dict, list[dict]]:
    """Parallel multi-start calibration via ``ProcessPoolExecutor``.

    Distributes calibration starts across CPU cores.  Each worker runs
    :func:`calibrate_scipy` independently and returns its result; the
    best result (lowest cost) is selected.

    .. note::
        On **Windows**, scripts that call this function must be guarded by
        ``if __name__ == '__main__':`` to prevent recursive spawning.
        Library code (non-script imports) does not require this guard.

    Parameters
    ----------
    data : list of (K, T, iv_mkt, vega)
    S0, r : float
    bounds : np.ndarray, shape (5, 2)
    n_starts : int
        Number of calibration starts (default 10).
    seed : int
        Random seed for reproducible starting points (default 42).
    max_workers : int or None
        Number of parallel workers.  ``None`` → use all available CPUs.
    **calibrate_kwargs
        Forwarded to :func:`calibrate_scipy` for each start.

    Returns
    -------
    best : dict
        Lowest-cost result dict (same structure as :func:`calibrate_scipy`).
    all_results : list of dict
        One result dict per start, ordered by start index.
    """
    rng   = np.random.default_rng(seed)
    lo    = bounds[:, 0]
    hi    = bounds[:, 1]
    n_dim = len(lo)

    starting_points = [lo + rng.random(n_dim) * (hi - lo) for _ in range(n_starts)]

    all_args = [
        (i, p0, data, S0, r, bounds, calibrate_kwargs)
        for i, p0 in enumerate(starting_points)
    ]

    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_calibration_worker, all_args))
    except Exception as exc:
        logger.warning(
            "ProcessPoolExecutor failed (%s); falling back to sequential.", exc
        )
        results = [_calibration_worker(args) for args in all_args]

    best = min(results, key=lambda res: res["cost"])
    return best, results


# ---------------------------------------------------------------------------
# Finite-difference Jacobian (used by Levenberg-Marquardt)
# ---------------------------------------------------------------------------

def jacobian(
    params: NDArray,
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    h: float = 1e-5,
    q: float = 0.0,
    objective_kind: str = "price_over_vega",
    vega_floor: float = 1e-8,
) -> NDArray:
    """Scale-aware central-difference Jacobian of ``objective``.

    ``h`` is a relative base step. Parameter ``j`` is perturbed by
    ``h * max(1, abs(params[j]))`` so that the calculation is not tied to one
    absolute unit across parameters with different natural scales.
    """
    if h <= 0.0:
        raise ValueError("h must be positive")
    n = len(params)
    m = len(data)
    J = np.zeros((m, n))
    for j in range(n):
        e = np.zeros(n)
        step = h * max(1.0, abs(float(params[j])))
        e[j] = step
        J[:, j] = (
            objective(
                params + e,
                data,
                S0,
                r,
                q=q,
                objective_kind=objective_kind,
                vega_floor=vega_floor,
            )
            - objective(
                params - e,
                data,
                S0,
                r,
                q=q,
                objective_kind=objective_kind,
                vega_floor=vega_floor,
            )
        ) / (2.0 * step)
    return J


# ---------------------------------------------------------------------------
# Levenberg-Marquardt (hand-rolled, retained for reference)
# ---------------------------------------------------------------------------

def levenberg_marquardt(
    params0: NDArray | tuple,
    data: list[tuple[float, float, float, float]],
    S0: float,
    r: float,
    bounds: NDArray,
    max_iter: int = 50,
    lambda0: float = 1e-3,
    tol: float = 1e-6,
    q: float = 0.0,
    objective_kind: str = "price_over_vega",
    vega_floor: float = 1e-8,
) -> NDArray:
    """Custom Levenberg–Marquardt calibration (hand-rolled).

    Retained for pedagogical reference.  For production use, prefer
    :func:`calibrate_scipy`.

    Parameters
    ----------
    params0 : array_like
        Initial guess.
    data : list of (K, T, iv_mkt, vega)
    S0, r : float
    bounds : np.ndarray, shape (5, 2)
    max_iter : int
        Maximum iterations (default 50).
    lambda0 : float
        Initial damping (default 1e-3).
    tol : float
        Step-norm convergence tolerance (default 1e-6).
    q : float
        Continuous dividend yield (default 0).
    objective_kind : {"price_over_vega", "iv"}
        Residual convention used consistently for residuals and Jacobians.

    Returns
    -------
    np.ndarray, shape (5,)
        Calibrated parameters.
    """
    params = np.array(params0, dtype=float)
    lam    = lambda0

    for iteration in range(max_iter):
        res = objective(
            params,
            data,
            S0,
            r,
            q=q,
            objective_kind=objective_kind,
            vega_floor=vega_floor,
        )
        J = jacobian(
            params,
            data,
            S0,
            r,
            q=q,
            objective_kind=objective_kind,
            vega_floor=vega_floor,
        )
        A    = J.T @ J + lam * np.eye(len(params))
        g    = J.T @ res
        step = np.linalg.solve(A, g)

        new_params = enforce_bounds(params - step, bounds)

        if np.linalg.norm(step) < tol:
            logger.debug("LM converged at iteration %d (||step||=%.2e)",
                         iteration, np.linalg.norm(step))
            break

        new_cost = np.sum(
            objective(
                new_params,
                data,
                S0,
                r,
                q=q,
                objective_kind=objective_kind,
                vega_floor=vega_floor,
            ) ** 2
        )
        if np.sum(res**2) > new_cost:
            params = new_params
            lam   *= 0.5
        else:
            lam   *= 2.0

    return params
