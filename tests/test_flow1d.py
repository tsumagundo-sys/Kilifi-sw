import numpy as np
import pytest
from swi.flow1d import solve_flow_1d


@pytest.mark.parametrize("n", [2, 8, 33])
def test_uniform_K_matches_exact(n):
    L, hL, hR = 100.0, 5.0, 2.0
    x, h = solve_flow_1d(n, L, 1e-3, hL, hR)
    exact = hL + (hR - hL) * x / L
    assert np.max(np.abs(h - exact)) < 1e-10


def _two_layer(n=40, L=100.0, K1=1e-3, K2=1e-4, hL=5.0, hR=2.0):
    Kfun = lambda x: np.where(x[0] < L / 2, K1, K2)
    x, h = solve_flow_1d(n, L, Kfun, hL, hR)
    q = (hL - hR) / ((L / 2) / K1 + (L / 2) / K2)
    h_int = hL - q * (L / 2) / K1
    exact = np.where(x <= L / 2,
                     hL - q * x / K1,
                     h_int - q * (x - L / 2) / K2)
    return x, h, exact, q, (K1, K2, L)


def test_two_layer_head_matches_exact():
    x, h, exact, q, _ = _two_layer()
    assert np.max(np.abs(h - exact)) < 1e-9


def test_two_layer_flux_is_constant_and_correct():
    x, h, exact, q, (K1, K2, L) = _two_layer()
    xm = 0.5 * (x[1:] + x[:-1])
    Km = np.where(xm < L / 2, K1, K2)
    qcell = -Km * np.diff(h) / np.diff(x)
    assert np.allclose(qcell, q, rtol=1e-8)
