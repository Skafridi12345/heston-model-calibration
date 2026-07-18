"""Corrected, reproducible Heston calibration used by the lecture notes.

This example keeps one convention from beginning to end:

* heston_cf describes the centred log-forward return;
* the Lewis pricer supplies the forward phase and discount factors;
* market quotes are stored as decimal implied volatilities;
* calibration residuals are price errors divided once by market vega.

Run from the repository root with:

    python -m examples.corrected_end_to_end_calibration
"""
from __future__ import annotations

import numpy as np

from heston.calibration import calibrate_scipy, jacobian_analytic
from heston.cf import heston_cf
from heston.implied_vol import black_scholes_vega, implied_vol_call
from heston.pricing import heston_call_price

S0 = 100.0
R = 0.01
Q = 0.00
TRUE_PARAMS = np.array([0.04, 1.50, 0.04, 0.50, -0.70])
INITIAL_GUESS = np.array([0.06, 1.00, 0.06, 0.40, -0.50])
BOUNDS = np.array(
    [
        [0.005, 0.20],
        [0.10, 5.00],
        [0.005, 0.20],
        [0.05, 1.50],
        [-0.95, -0.05],
    ]
)


def build_synthetic_market() -> list[tuple[float, float, float, float]]:
    """Return (strike, maturity, market IV, market vega) tuples."""
    quotes = []
    for maturity in (0.5, 1.0, 2.0):
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
        prices = heston_call_price(
            S0, strikes, maturity, R, tuple(TRUE_PARAMS), q=Q
        )
        for strike, price in zip(strikes, prices):
            market_iv = implied_vol_call(
                S0, strike, maturity, R, float(price), q=Q
            )
            market_vega = black_scholes_vega(
                S0, strike, maturity, R, market_iv, q=Q
            )
            quotes.append((strike, maturity, market_iv, market_vega))
    return quotes


def main() -> None:
    data = build_synthetic_market()

    # A complete trace for the one-year at-the-money quote.
    strike = 100.0
    maturity = 1.0
    forward = S0 * np.exp((R - Q) * maturity)
    cf_at_one = heston_cf(1.0, maturity, tuple(TRUE_PARAMS))
    price = heston_call_price(
        S0, strike, maturity, R, tuple(TRUE_PARAMS), q=Q
    )
    implied_vol = implied_vol_call(S0, strike, maturity, R, price, q=Q)
    vega = black_scholes_vega(
        S0, strike, maturity, R, implied_vol, q=Q
    )

    print("One-quote trace")
    print(f"  forward F_0T       = {forward:.8f}")
    print(
        "  phi_Y(1; T)        = "
        f"{cf_at_one.real:.10f} {cf_at_one.imag:+.10f}i"
    )
    print(f"  Heston call price  = {price:.8f}")
    print(f"  implied volatility = {implied_vol:.8f}")
    print(f"  BS vega             = {vega:.8f}")

    result = calibrate_scipy(
        INITIAL_GUESS,
        data,
        S0,
        R,
        BOUNDS,
        q=Q,
        objective_kind="price_over_vega",
        jac="analytic",
        max_nfev=500,
        gtol=1e-10,
        ftol=1e-12,
        xtol=1e-12,
    )

    rmse = float(np.sqrt(np.mean(result["residuals"] ** 2)))
    print("\nCalibration")
    print(f"  success             = {result['success']}")
    print(f"  function evaluations= {result['nfev']}")
    print(f"  final cost          = {result['cost']:.12e}")
    print(f"  vol-unit RMSE       = {rmse:.12e}")
    for name, truth, estimate in zip(
        ("v0", "kappa", "theta", "sigma", "rho"),
        TRUE_PARAMS,
        result["params"],
    ):
        print(
            f"  {name:5s}: true={truth: .8f}  "
            f"calibrated={estimate: .8f}"
        )

    # Scale columns before the SVD because raw parameter units are different.
    parameter_scales = np.array([0.04, 1.50, 0.04, 0.50, 0.70])
    jacobian = jacobian_analytic(
        result["params"],
        data,
        S0,
        R,
        q=Q,
        objective_kind="price_over_vega",
    )
    singular_values = np.linalg.svd(
        jacobian @ np.diag(parameter_scales), compute_uv=False
    )
    print("\nScaled-Jacobian singular values")
    print("  " + "  ".join(f"{value:.8e}" for value in singular_values))
    print(f"  condition number    = {singular_values[0]/singular_values[-1]:.4e}")


if __name__ == "__main__":
    main()
