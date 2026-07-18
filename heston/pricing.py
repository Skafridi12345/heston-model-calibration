"""Fourier-based European call pricing under the Heston model.

Uses the Lewis (2001) formula::

    C = S0·exp(−qT)
        − sqrt(S0·K)·exp(−(r+q)T/2)/π
          · ∫₀^∞ Re[exp(−iu·k)·φ_Y(u−½i;T)/(u²+¼)] du

where ``k = log(K/F_0T)``, ``F_0T = S0·exp((r−q)T)``, and ``φ_Y`` is the
characteristic function of ``Y_T = log(S_T/F_0T)``.

Integration methods
-------------------
``method='trapz'`` (default)
    Uniform trapezoidal rule on [0, umax] with N nodes.  Accuracy depends on
    maturity, moneyness and the Heston parameters and must be checked by
    varying both N and umax.

``method='gl'`` / ``method='gauss-legendre'``
    n-point Gauss-Legendre quadrature on [0, umax].  Maps the GL nodes
    from [−1, 1] to [0, umax] and evaluates the integrand at those nodes::

        ∫₀^{umax} f(u) du ≈ (umax/2) · Σᵢ wᵢ · f(xᵢ)

    The Lewis integrand is oscillatory (exp(−iuk) phase), so observed
    convergence depends on the contract.  GL is provided as a reproducible
    alternative for comparison and convergence studies.

Both methods support vectorised pricing over an array of strikes.

References
----------
Lewis, A. L. (2001). A simple option formula for general jump-diffusion and
other exponential Lévy processes. *SSRN Working Paper*.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss as _leggauss
from numpy.typing import NDArray

from .cf import heston_cf

# NumPy ≥ 2.0 renamed np.trapz → np.trapezoid; support both.
try:
    _trapezoid = np.trapezoid  # type: ignore[attr-defined]
except AttributeError:
    _trapezoid = np.trapz  # type: ignore[attr-defined]

# Module-level cache for GL nodes — avoids recomputation across calibration calls.
_GL_CACHE: dict[tuple[int, float], tuple[NDArray, NDArray]] = {}


# ---------------------------------------------------------------------------
# Integration grids
# ---------------------------------------------------------------------------

def _make_integration_grid(N: int, umax: float) -> NDArray:
    """Uniform grid on [0, umax] with N points."""
    if N < 2:
        raise ValueError("N must be at least 2")
    if not np.isfinite(umax) or umax <= 0.0:
        raise ValueError("umax must be finite and positive")
    return np.linspace(0.0, umax, N)


def _gauss_legendre_grid(n: int = 64, umax: float = 100.0) -> tuple[NDArray, NDArray]:
    """n-point Gauss-Legendre nodes and weights on [0, umax] (cached).

    Maps the standard GL nodes on [−1, 1] to [0, umax] via::

        x_i = (umax/2) · (ξᵢ + 1),   w_i = (umax/2) · ωᵢ

    so that ``Σᵢ wᵢ f(xᵢ) ≈ ∫₀^{umax} f(u) du``.

    Parameters
    ----------
    n : int
        Number of quadrature nodes (default 64).
    umax : float
        Upper bound of the integration interval (default 100.0).

    Returns
    -------
    x : np.ndarray, shape (n,)
        Quadrature nodes in [0, umax].
    w : np.ndarray, shape (n,)
        Corresponding weights (include the Jacobian factor umax/2).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not np.isfinite(umax) or umax <= 0.0:
        raise ValueError("umax must be finite and positive")
    key = (n, umax)
    if key not in _GL_CACHE:
        xi, wi   = _leggauss(n)
        x = 0.5 * umax * (xi + 1.0)
        w = 0.5 * umax * wi
        _GL_CACHE[key] = (np.asarray(x), np.asarray(w))
    return _GL_CACHE[key]


# ---------------------------------------------------------------------------
# Complex-step helper (used by calibration.jacobian_cs)
# ---------------------------------------------------------------------------

def _heston_call_price_cs(
    S0: float,
    K: float | NDArray,
    T: float,
    r: float,
    params: tuple,
    N: int = 2000,
    umax: float = 100.0,
) -> complex | NDArray:
    """Disabled complex-step helper retained for API compatibility.

    The undamped Lewis integral is complex-valued even for real parameters, so
    ``imag(f(p + ih))/h`` contains an O(1)/h baseline term and is not a valid
    price derivative.  Use :func:`heston.calibration.jacobian_analytic` or a
    finite-difference audit instead.
    """
    raise NotImplementedError(
        "Complex-step differentiation is invalid for this Lewis representation"
    )


# ---------------------------------------------------------------------------
# Main pricing function
# ---------------------------------------------------------------------------

def heston_call_price(
    S0: float,
    K: float | NDArray,
    T: float,
    r: float,
    params: tuple[float, float, float, float, float],
    N: int = 2000,
    umax: float = 100.0,
    method: str = "trapz",
    n_gl: int = 64,
    q: float = 0.0,
) -> float | NDArray:
    """European call price under the Heston model (Lewis 2001).

    Parameters
    ----------
    S0 : float
        Current spot price.
    K : float or array_like
        Strike price(s).  Scalar or 1-D array; the CF is evaluated once per
        maturity regardless of how many strikes are requested.
    T : float
        Time to maturity in years.
    r : float
        Continuously compounded risk-free rate.
    params : tuple of float
        Heston parameters ``(v0, kappa, theta, sigma, rho)``.
    N : int
        Trapezoidal rule nodes (``method='trapz'`` only, default 2000).
    umax : float
        Upper integration bound in both methods (default 100.0).
    method : str
        ``'trapz'`` (default) — uniform trapezoidal rule on [0, umax].
        ``'gl'`` / ``'gauss-legendre'`` — Gauss-Legendre on [0, umax].
    n_gl : int
        Gauss-Legendre nodes (``method='gl'`` only, default 64).
    q : float
        Continuously compounded dividend yield (default 0).

    Returns
    -------
    float or np.ndarray
        Call price(s).  Scalar when ``K`` is scalar, array otherwise.

    Notes
    -----
    The characteristic function is centred on the forward.  Therefore the
    phase uses ``log(K/F_0T)`` and the leading terms contain both rate and
    dividend discount factors.  Numerical accuracy must be established over
    the intended strike, maturity and parameter region; the defaults are not a
    uniform error guarantee.
    """
    scalar_input = np.ndim(K) == 0
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))

    if S0 <= 0.0 or T <= 0.0 or not np.isfinite(S0 + T + r + q):
        raise ValueError("S0 and T must be positive and all market inputs finite")
    if np.any(~np.isfinite(K_arr)) or np.any(K_arr <= 0.0):
        raise ValueError("All strikes must be finite and positive")
    v0, kappa, theta, sigma, rho = params
    if any(not np.isfinite(float(x)) for x in (v0, kappa, theta, sigma, rho)):
        raise ValueError("All Heston parameters must be finite")
    if min(v0, kappa, theta, sigma) <= 0.0 or not (-1.0 < rho < 1.0):
        raise ValueError("Heston parameters must be positive with -1 < rho < 1")

    forward = S0 * np.exp((r - q) * T)
    log_mk = np.log(K_arr / forward)

    if method in ("gl", "gauss-legendre"):
        u, w = _gauss_legendre_grid(n_gl, umax)
        phi    = heston_cf(u - 0.5j, T, params)
        kernel = phi / (u**2 + 0.25)
        # Integrand: shape (n_gl, M)
        integrand = np.real(
            kernel[:, None] * np.exp(-1j * u[:, None] * log_mk[None, :])
        )
        # GL sum: Σᵢ wᵢ · f(xᵢ)  (weights already include Jacobian umax/2)
        integral = np.sum(w[:, None] * integrand, axis=0)

    elif method in ("trapz", "trapezoid"):
        # Default: uniform trapezoidal rule
        u      = _make_integration_grid(N, umax)
        phi    = heston_cf(u - 0.5j, T, params)
        kernel = phi / (u**2 + 0.25)
        integrand = np.real(
            kernel[:, None] * np.exp(-1j * u[:, None] * log_mk[None, :])
        )
        integral = _trapezoid(integrand, u, axis=0)
    else:
        raise ValueError(
            "Unknown integration method; use 'trapz', 'trapezoid', 'gl', "
            "or 'gauss-legendre'"
        )

    prices = (
        S0 * np.exp(-q * T)
        - np.sqrt(S0 * K_arr)
        * np.exp(-0.5 * (r + q) * T)
        / np.pi
        * integral
    )
    return float(prices[0]) if scalar_input else prices
