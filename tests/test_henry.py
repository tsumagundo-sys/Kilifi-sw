import numpy as np
import pytest
import ufl
from mpi4py import MPI
from dolfinx import mesh

from swi.coupled import facets_where, remaining_boundary_facets
from swi.henry import make_henry, run_to_steady, water_fluxes
from swi.mixed import solve_mixed_darcy, l2_error
from swi.reference import crossing


def box(nx, ny, Lx, H):
    pts = np.array([[0.0, 0.0], [Lx, H]])
    return mesh.create_rectangle(MPI.COMM_WORLD, pts, [nx, ny], mesh.CellType.triangle)


def left_right_rest(domain, Lx):
    left = facets_where(domain, lambda x: np.isclose(x[0], 0.0))
    right = facets_where(domain, lambda x: np.isclose(x[0], Lx))
    return left, right, remaining_boundary_facets(domain, [left, right])


def inflow_field(q_in):
    return lambda x: np.vstack((np.full(x.shape[1], q_in), np.zeros(x.shape[1])))


def cell_values(domain, fn):
    tdim = domain.topology.dim
    n = domain.topology.index_map(tdim).size_local
    V = fn.function_space
    dofs = np.array([V.dofmap.cell_dofs(c)[0] for c in range(n)])
    return fn.x.array[dofs]


def midpoints(domain):
    tdim = domain.topology.dim
    n = domain.topology.index_map(tdim).size_local
    return mesh.compute_midpoints(domain, tdim, np.arange(n, dtype=np.int32))


# ---------- exact tests of the new boundary conditions ----------

def test_prescribed_inflow_flux_gives_uniform_flow_and_linear_head():
    Lx, H, K, q_in = 2.0, 1.0, 10.0, 5.0
    domain = box(8, 4, Lx, H)
    left, right, noflow = left_right_rest(domain, Lx)
    res = solve_mixed_darcy(domain, K, 0.0, [(right, 0.0)], noflow,
                            flux_data=[(left, inflow_field(q_in))])
    assert l2_error(domain, ufl.as_vector((q_in, 0.0)), res["q"]) < 1e-9
    x = midpoints(domain)[:, 0]
    assert np.max(np.abs(cell_values(domain, res["h"]) - q_in * (Lx - x) / K)) < 1e-9


def test_henry_boundaries_with_seawater_everywhere_give_uniform_flow_and_hydrostatic_head():
    # c = 1 everywhere: q = (q_in, 0) and h = H + eps (H - z) + q_in (Lx - x) / K exactly.
    Lx, H, K, q_in, eps = 2.0, 1.0, 864.0, 5.7024, 0.0245
    domain = box(8, 4, Lx, H)
    left, right, noflow = left_right_rest(domain, Lx)
    z = ufl.SpatialCoordinate(domain)[1]
    res = solve_mixed_darcy(domain, K, 0.0, [(right, H + eps * (H - z))], noflow,
                            buoyancy=(eps, 1.0), flux_data=[(left, inflow_field(q_in))])
    assert l2_error(domain, ufl.as_vector((q_in, 0.0)), res["q"]) < 1e-8 * q_in
    mp = midpoints(domain)
    exact = H + eps * (H - mp[:, 1]) + q_in * (Lx - mp[:, 0]) / K
    assert np.max(np.abs(cell_values(domain, res["h"]) - exact)) < 1e-8


# ---------- a coarse end-to-end run ----------

@pytest.fixture(scope="module")
def coarse_henry():
    sim = make_henry(nx=20, ny=10)
    history, reached = run_to_steady(sim, dt=0.025, tmax=1.2, rate_tol=1e-3, maxit=60)
    return sim, history, reached


def test_coarse_henry_reaches_steady_state_with_converged_picard_loops(coarse_henry):
    sim, history, reached = coarse_henry
    assert reached
    assert all(h["converged"] for h in history)


def test_coarse_henry_water_balance_closes(coarse_henry):
    sim, history, reached = coarse_henry
    fluxes = water_fluxes(sim)
    q_total = sim.params["inflow"]
    assert abs(fluxes["left"] + q_total) < 1e-6 * q_total          # inflow is the prescribed flux
    assert abs(fluxes["left"] + fluxes["right"]) < 1e-6 * q_total  # and the sea face carries it all out


def test_coarse_henry_salt_balance_closes_every_step(coarse_henry):
    sim, history, reached = coarse_henry
    assert max(abs(h["salt_residual"]) for h in history) < 1e-8


def test_coarse_henry_is_a_salt_wedge(coarse_henry):
    sim, history, reached = coarse_henry
    pts = sim.V.tabulate_dof_coordinates()
    c = sim.c.x.array
    assert c.min() > -0.05 and c.max() < 1.05
    bottom = np.isclose(pts[:, 1], 0.0)
    top = np.isclose(pts[:, 1], 1.0)
    xb, cb = pts[bottom, 0], c[bottom]
    xt, ct = pts[top, 0], c[top]
    ob, ot = np.argsort(xb), np.argsort(xt)
    assert np.all(cb[ob] >= ct[ot] - 1e-3)                          # salt lies below fresh water
    toe = crossing(cb[ob], xb[ob], 0.5)
    assert toe is not None and 1.05 < toe < 1.40                    # wide band: coarse mesh (prototype of MODFLOW's scheme: 1.256)