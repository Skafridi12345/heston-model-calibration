"""Black-Scholes pricing, vega and implied-volatility inversion.

The functions support a constant continuously compounded risk-free rate and
continuous dividend yield.  Implied volatility is inverted with Brent's
method (``scipy.optimize.brentq``), which retains a bracket while using faster
interpolation steps when they are safe.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_scholes_call(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """Black-Scholes European call price with continuous dividend yield.

    Parameters
    ----------
    S0 : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to maturity in years.
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Implied / realised volatility (annualised, > 0).
    q : float
        Continuously compounded dividend yield (default 0).

    Returns
    -------
    float
        Call option price.
    """
    sqrtT = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    return float(
        S0 * np.exp(-q * T) * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )


def black_scholes_vega(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """Black-Scholes call vega per unit of decimal volatility.

    For example, a returned vega of 25 means that a volatility change of
    ``0.01`` (one volatility point) changes price by approximately ``0.25``.
    """
    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        return np.nan
    sqrtT = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrtT)
    return float(S0 * np.exp(-q * T) * norm.pdf(d1) * sqrtT)


def implied_vol_call(
    S0: float,
    K: float,
    T: float,
    r: float,
    price: float,
    tol: float = 1e-8,
    max_iter: int = 100,
    q: float = 0.0,
) -> float:
    """Implied volatility of a European call via Brent's method.

    Inverts the Black-Scholes formula to recover the volatility σ such that
    ``black_scholes_call(S0, K, T, r, σ) == price``.

    Parameters
    ----------
    S0 : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to maturity in years.
    r : float
        Continuously compounded risk-free rate.
    price : float
        Observed call price (from market or from a pricing model).
    tol : float
        Absolute tolerance on the recovered volatility (default 1e-8).
    max_iter : int
        Maximum number of function evaluations passed to brentq (default 100).
    q : float
        Continuously compounded dividend yield (default 0).

    Returns
    -------
    float
        Implied volatility, or ``np.nan`` if inversion fails.

    Notes
    -----
    Returns ``np.nan`` when ``price`` violates no-arbitrage bounds, i.e.
    ``price <= intrinsic_value`` or ``price >= S0*exp(-qT)``.  This prevents
    calibration from crashing on a single bad pricing evaluation.

    The search interval for σ is [1e-8, 5.0].  Volatilities outside this
    range are unlikely in practice; returning nan is preferable to silently
    extrapolating.
    """
    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or not np.isfinite(price):
        return np.nan

    prepaid_spot = S0 * np.exp(-q * T)
    intrinsic = max(prepaid_spot - K * np.exp(-r * T), 0.0)

    # No-arbitrage bounds check
    if price <= intrinsic or price >= prepaid_spot:
        return np.nan

    sigma_lo, sigma_hi = 1e-8, 5.0

    # Verify the search interval brackets a root
    f_lo = black_scholes_call(S0, K, T, r, sigma_lo, q=q) - price
    f_hi = black_scholes_call(S0, K, T, r, sigma_hi, q=q) - price
    if f_lo >= 0 or f_hi <= 0:
        return np.nan

    try:
        iv = brentq(
            lambda sigma: black_scholes_call(S0, K, T, r, sigma, q=q) - price,
            sigma_lo,
            sigma_hi,
            xtol=tol,
            maxiter=max_iter,
            full_output=False,
        )
        return float(iv)
    except ValueError:
        return np.nan
