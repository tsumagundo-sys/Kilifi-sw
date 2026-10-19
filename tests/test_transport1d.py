import numpy as np
import pytest
from swi.analytic import ogata_banks
from swi.transport1d import solve_steady_ad_1d, solve_transient_ad_1d

# ---- Test A: steady boundary layer, exact answer known ----
L, v, D = 1.0, 1.0, 0.01          # Pe = vL/D = 100


def steady_exact(x):
    Pe = v * L / D
    return np.expm1(Pe * x / L) / np.expm1(Pe)


@pytest.mark.parametrize("n", [10, 20, 50, 100, 200])
def test_supg_is_nodally_exact_and_monotone(n):
    x, c = solve_steady_ad_1d(n, L, v, D, 0.0, 1.0, supg=True)
    assert np.max(np.abs(c - steady_exact(x))) < 1e-10
    assert np.all(np.diff(c) >= -1e-12)


@pytest.mark.parametrize("n", [10, 20])
def test_galerkin_oscillates_when_mesh_peclet_above_one(n):
    # n = 10 -> Pe_h = 5, n = 20 -> Pe_h = 2.5
    x, c = solve_steady_ad_1d(n, L, v, D, 0.0, 1.0, supg=False)
    assert c.min() < -0.1


def test_galerkin_is_monotone_when_mesh_peclet_below_one():
    # n = 100 -> Pe_h = 0.5
    x, c = solve_steady_ad_1d(100, L, v, D, 0.0, 1.0, supg=False)
    assert np.all(np.diff(c) >= -1e-12)


# ---- Test B: transient front against Ogata-Banks ----
LT, VT, DT, TT = 10.0, 1.0, 0.002, 5.0


def transient_error(n, **kw):
    x, c = solve_transient_ad_1d(n, nsteps=n, L=LT, v=VT, D=DT, t_end=TT, **kw)   # Courant number 0.5
    exact = ogata_banks(x, TT, VT, DT)
    return float(np.sqrt((LT / n) * np.sum((c - exact) ** 2))), c


@pytest.fixture(scope="module")
def supg_study():
    ns = [100, 200, 400]
    out = [transient_error(n, supg=True) for n in ns]
    return ns, np.array([o[0] for o in out]), out[-1][1]


def test_galerkin_overshoots_on_coarse_mesh():
    err, c = transient_error(100, supg=False)
    assert c.max() > 1.03


def test_transient_error_decreases_with_refinement(supg_study):
    ns, errs, c_fine = supg_study
    assert np.all(np.diff(errs) < 0)


def test_transient_convergence_rate_and_size(supg_study):
    ns, errs, c_fine = supg_study
    rate = np.log(errs[-2] / errs[-1]) / np.log(2.0)
    assert rate > 0.8
    assert errs[-1] < 2.5e-2


def test_supg_front_is_wiggle_free_on_fine_mesh(supg_study):
    ns, errs, c_fine = supg_study
    assert c_fine.min() > -1e-3 and c_fine.max() < 1.005