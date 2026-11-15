import numpy as np
import pytest
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem

from swi.analytic import ogata_banks_flux
from swi.transport import transport_step, salt_balance

D_T, L_T, T_T, V_T, POR = 0.05, 10.0, 3.0, 1.0, 0.35


def run_transport(n, ny=2):
    """Uniform flow through a thin strip; the exact solution depends on x only."""
    H = ny * L_T / n                                      # square cells, so h = dx
    pts = np.array([[0.0, 0.0], [L_T, H]])
    domain = mesh.create_rectangle(MPI.COMM_WORLD, pts, [n, ny], mesh.CellType.triangle)
    domain.topology.create_connectivity(1, 2)
    V = fem.functionspace(domain, ("Lagrange", 1))
    left = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0.0))
    inflow = [(left, 1.0)]
    q = ufl.as_vector((POR * V_T, 0.0))                   # pore velocity = V_T

    c = fem.Function(V)
    dt = T_T / n
    balance = 0.0
    for _ in range(n):
        c_new = transport_step(V, c, q, POR, D_T, dt, inflow, theta=0.5)
        balance = max(balance, abs(salt_balance(V, c_new, c, q, POR, dt, inflow, theta=0.5)))
        c.x.array[:] = c_new.x.array

    x = V.tabulate_dof_coordinates()[:, 0]
    exact = ogata_banks_flux(x, T_T, V_T, D_T)
    err = float(np.sqrt((L_T / n) * np.sum((c.x.array - exact) ** 2) / (ny + 1)))
    keys, inv = np.unique(np.round(x, 10), return_inverse=True)
    spread = max(float(np.ptp(c.x.array[inv == i])) for i in range(len(keys)))
    return {"err": err, "spread": spread, "balance": balance, "c": c.x.array.copy()}


@pytest.fixture(scope="module")
def study():
    return [run_transport(n) for n in (25, 50, 100)]


def test_error_against_the_exact_solution_converges(study):
    errs = np.array([r["err"] for r in study])
    assert np.all(np.diff(errs) < 0)
    assert errs[-1] < 6e-3
    assert np.log(errs[-2] / errs[-1]) / np.log(2.0) > 0.8


def test_strip_solution_becomes_uniform_across_the_strip_as_the_mesh_is_refined(study):
    spreads = np.array([r["spread"] for r in study])
    assert np.all(np.diff(spreads) < 0)
    assert spreads[-1] < 2e-3                 # 2D prototype of the same scheme: 3.3e-2, 4.3e-3, 4.9e-4


def test_salt_is_conserved_exactly_every_step(study):
    assert all(r["balance"] < 1e-9 for r in study)


def test_finest_front_has_no_wiggles(study):
    c = study[-1]["c"]
    assert c.min() > -1e-3 and c.max() < 1.005