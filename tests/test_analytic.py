import numpy as np
from swi.analytic import ogata_banks

v, D = 1.0, 0.01


def test_inlet_value_is_c0():
    for t in [0.5, 3.0, 10.0]:
        assert abs(ogata_banks(np.array([0.0]), t, v, D)[0] - 1.0) < 1e-12


def test_far_field_is_zero():
    assert ogata_banks(np.array([9.0]), 1.0, v, D)[0] < 1e-12


def test_front_is_monotone_decreasing():
    x = np.linspace(0.0, 10.0, 400)
    c = ogata_banks(x, 5.0, v, D)
    assert np.all(np.diff(c) <= 1e-14)


def test_satisfies_the_pde():
    # central finite differences of the formula itself: c_t + v c_x - D c_xx should be ~0
    t, e = 3.0, 1e-4
    x = np.linspace(0.5, 6.0, 12)
    c = lambda xx, tt: ogata_banks(xx, tt, v, D)
    ct = (c(x, t + e) - c(x, t - e)) / (2 * e)
    cx = (c(x + e, t) - c(x - e, t)) / (2 * e)
    cxx = (c(x + e, t) - 2 * c(x, t) + c(x - e, t)) / e**2
    assert np.max(np.abs(ct + v * cx - D * cxx)) < 1e-6
import pytest
from swi.analytic import ogata_banks_flux


def test_flux_inlet_solution_satisfies_the_pde():
    t, e = 3.0, 1e-4
    x = np.linspace(0.5, 6.0, 12)
    c = lambda xx, tt: ogata_banks_flux(xx, tt, v, D)
    ct = (c(x, t + e) - c(x, t - e)) / (2 * e)
    cx = (c(x + e, t) - c(x - e, t)) / (2 * e)
    cxx = (c(x + e, t) - 2 * c(x, t) + c(x - e, t)) / e**2
    assert np.max(np.abs(ct + v * cx - D * cxx)) < 1e-6


@pytest.mark.parametrize("t", [0.5, 3.0])
def test_flux_inlet_solution_satisfies_the_inlet_condition(t):
    h = 1e-6
    c0 = ogata_banks_flux(np.array([0.0]), t, v, D)[0]
    c1 = ogata_banks_flux(np.array([h]), t, v, D)[0]
    assert abs(v * c0 - D * (c1 - c0) / h - v) < 1e-5


def test_flux_inlet_differs_from_the_dirichlet_inlet_by_about_D_over_v():
    x = np.linspace(0.0, 10.0, 2000)
    d = np.max(np.abs(ogata_banks_flux(x, 3.0, v, D) - ogata_banks(x, 3.0, v, D)))
    assert 0.005 < d < 0.03