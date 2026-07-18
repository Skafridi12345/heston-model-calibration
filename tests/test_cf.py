"""Tests for the Heston characteristic function."""
import numpy as np
import pytest

from heston.cf import heston_cf, heston_cf_and_grads

PARAMS = (0.04, 1.5, 0.04, 0.5, -0.7)


def test_cf_scalar_real_input_is_finite():
    phi = heston_cf(1.0, 1.0, PARAMS)
    assert np.isfinite(np.real(phi))
    assert np.isfinite(np.imag(phi))


def test_cf_array_input_all_finite():
    u = np.linspace(0.1, 20.0, 100)
    phi = heston_cf(u, 1.0, PARAMS)
    assert phi.shape == (100,)
    assert np.all(np.isfinite(np.abs(phi)))


def test_cf_at_zero_is_one():
    """φ(0; T) = E[e^0] = 1 for any T."""
    phi = heston_cf(0.0, 1.0, PARAMS)
    assert abs(phi - 1.0) < 1e-10


def test_cf_satisfies_forward_martingale_condition():
    """For Y=log(S/F), E[exp(Y)] = phi(-i) = 1."""
    phi = heston_cf(-1.0j, 1.0, PARAMS)
    assert abs(phi - 1.0) < 1e-10


def test_cf_martingale_anchor_is_stable_when_kappa_minus_rho_sigma_is_negative():
    """The Little-Trap ratio has a removable singularity at u=-i."""
    stressed = (0.04, 0.10, 0.04, 1.50, 0.90)
    assert heston_cf(-1.0j, 1.0, stressed) == pytest.approx(1.0 + 0.0j)


@pytest.mark.parametrize("u", [0.0, -1.0j])
def test_cf_anchor_gradients_are_zero(u):
    outputs = heston_cf_and_grads(u, 1.0, PARAMS)
    assert outputs[0] == pytest.approx(1.0 + 0.0j)
    np.testing.assert_allclose(outputs[1:], 0.0, atol=0.0)


def test_cf_has_conjugate_symmetry_on_real_axis():
    """A real-valued random variable has phi(-u)=conj(phi(u))."""
    u = np.linspace(0.0, 25.0, 101)
    np.testing.assert_allclose(
        heston_cf(-u, 1.3, PARAMS),
        np.conjugate(heston_cf(u, 1.3, PARAMS)),
        rtol=1e-12,
        atol=1e-12,
    )


def test_cf_complex_shift_all_finite():
    """Lewis formula uses u − 0.5j; the CF must be finite there."""
    u = np.linspace(1e-4, 100.0, 2000) - 0.5j
    phi = heston_cf(u, 1.0, PARAMS)
    assert np.all(np.isfinite(np.abs(phi)))


def test_cf_multiple_maturities():
    for T in [0.1, 0.25, 0.5, 1.0, 2.0]:
        phi = heston_cf(1.0, T, PARAMS)
        assert np.isfinite(np.real(phi)), f"CF non-finite for T={T}"


def test_cf_modulus_bounded_by_one_at_real_u():
    """For purely real u, |φ(u)| ≤ 1 (characteristic function property)."""
    u = np.linspace(0.1, 50.0, 200)
    phi = heston_cf(u, 1.0, PARAMS)
    assert np.all(np.abs(phi) <= 1.0 + 1e-10)
