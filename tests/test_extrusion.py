import numpy as np
import pytest
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem

from swi.analytic import ogata_banks_flux
from swi.coupled import facets_where, remaining_boundary_facets
from swi.henry import (make_henry, make_henry3d, run_to_steady, water_fluxes, y_spread,
                       toe_on_bottom)
from swi.mixed import solve_mixed_darcy, l2_error, mass_balance
from swi.transport import transport_step, salt_balance

EPS = 0.0245


def box3(nx, ny, nz, Lx, W, H):
    pts = np.array([[0.0, 0.0, 0.0], [Lx, W, H]])
    return mesh.create_box(MPI.COMM_WORLD, pts, [nx, ny, nz], mesh.CellType.tetrahedron)


def inflow3(q_in):
    return lambda x: np.vstack((np.full(x.shape[1], q_in), np.zeros(x.shape[1]), np.zeros(x.shape[1])))


def dg0(domain, fun):
    f = fem.Function(fem.functionspace(domain, ("DG", 0)))
    f.interpolate(fun)
    return f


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


def left_right_rest(domain, Lx):
    left = facets_where(domain, lambda x: np.isclose(x[0], 0.0))
    right = facets_where(domain, lambda x: np.isclose(x[0], Lx))
    return left, right, remaining_boundary_facets(domain, [left, right])


# ---------- A. flow problems the element space represents exactly (round-off level) ----------

def test_3d_prescribed_inflow_flux_gives_uniform_flow_and_linear_head():
    Lx, W, H, K, q_in = 2.0, 0.5, 1.0, 10.0, 5.0
    domain = box3(8, 2, 4, Lx, W, H)
    left, right, noflow = left_right_rest(domain, Lx)
    res = solve_mixed_darcy(domain, K, 0.0, [(right, 0.0)], noflow,
                            flux_data=[(left, inflow3(q_in))])
    assert l2_error(domain, ufl.as_vector((q_in, 0.0, 0.0)), res["q"]) < 1e-9 * q_in * np.sqrt(Lx * W * H)
    x = midpoints(domain)[:, 0]
    assert np.max(np.abs(cell_values(domain, res["h"]) - q_in * (Lx - x) / K)) < 1e-9


def test_3d_henry_boundaries_with_seawater_everywhere_use_z_as_the_vertical():
    # c = 1 everywhere: q = (q_in, 0, 0) and h = H + eps (H - z) + q_in (Lx - x) / K exactly.
    Lx, W, H, K, q_in = 2.0, 0.5, 1.0, 864.0, 5.7024
    domain = box3(8, 2, 4, Lx, W, H)
    left, right, noflow = left_right_rest(domain, Lx)
    z = ufl.SpatialCoordinate(domain)[2]
    res = solve_mixed_darcy(domain, K, 0.0, [(right, H + EPS * (H - z))], noflow,
                            buoyancy=(EPS, 1.0), flux_data=[(left, inflow3(q_in))])
    assert l2_error(domain, ufl.as_vector((q_in, 0.0, 0.0)), res["q"]) < 1e-8 * q_in * np.sqrt(Lx * W * H)
    mp = midpoints(domain)
    exact = H + EPS * (H - mp[:, 2]) + q_in * (Lx - mp[:, 0]) / K
    assert np.max(np.abs(cell_values(domain, res["h"]) - exact)) < 1e-8


@pytest.mark.parametrize("salt", ["below", "above"])
def test_3d_hydrostatic_column_has_no_flow_and_the_exact_head(salt):
    H, zi = 1.0, 0.5
    domain = box3(2, 2, 8, 1.0, 1.0, H)              # the interface z = 0.5 lies on a mesh plane
    if salt == "below":
        cfun = dg0(domain, lambda x: np.where(x[2] < zi, 1.0, 0.0))
    else:
        cfun = dg0(domain, lambda x: np.where(x[2] > zi, 1.0, 0.0))
    top = facets_where(domain, lambda x: np.isclose(x[2], H))
    noflow = remaining_boundary_facets(domain, [top])
    res = solve_mixed_darcy(domain, 1.0, 0.0, [(top, 0.0)], noflow, buoyancy=(EPS, cfun))
    assert np.max(np.abs(res["q"].x.array)) < 1e-10          # nothing moves
    z = midpoints(domain)[:, 2]
    exact = EPS * np.maximum(0.0, zi - z) if salt == "below" else EPS * (H - np.maximum(z, zi))
    assert np.max(np.abs(cell_values(domain, res["h"]) - exact)) < 1e-10


def test_3d_flow_at_depth_goes_from_the_salt_side_towards_the_fresh_side():
    Lx, W, H = 2.0, 0.2, 1.0
    domain = box3(20, 2, 10, Lx, W, H)
    cfun = dg0(domain, lambda x: np.where(x[0] < Lx / 2, 1.0, 0.0))
    top = facets_where(domain, lambda x: np.isclose(x[2], H))
    noflow = remaining_boundary_facets(domain, [top])
    res = solve_mixed_darcy(domain, 1.0, 0.0, [(top, 0.0)], noflow, buoyancy=(EPS, cfun))
    x = ufl.SpatialCoordinate(domain)
    lower = ufl.conditional(x[2] < 0.5, 1.0, 0.0)
    form = fem.form(res["q"][0] * lower * ufl.dx(metadata={"quadrature_degree": 6}))
    flux = domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)
    assert 0.8e-3 < flux < 1.6e-3         # the 2D test gave 0.004 to 0.008 per unit width; here the width is 0.2
    assert mass_balance(domain, res["q"], 0.0)["max_cell_imbalance"] < 1e-10


# ---------- B. transport along a 3D slab converges to the same exact solution as in 2D ----------

D_T, L_T, T_T, V_T, POR = 0.05, 10.0, 3.0, 1.0, 0.35


def run_transport3d(n, m=2):
    dx = L_T / n
    pts = np.array([[0.0, 0.0, 0.0], [L_T, m * dx, m * dx]])
    domain = mesh.create_box(MPI.COMM_WORLD, pts, [n, m, m], mesh.CellType.tetrahedron)
    left = facets_where(domain, lambda x: np.isclose(x[0], 0.0))
    V = fem.functionspace(domain, ("Lagrange", 1))
    inflow = [(left, 1.0)]
    q = ufl.as_vector((POR * V_T, 0.0, 0.0))
    c = fem.Function(V)
    dt = T_T / n
    balance = 0.0
    for _ in range(n):
        c_new = transport_step(V, c, q, POR, D_T, dt, inflow, theta=0.5)
        balance = max(balance, abs(salt_balance(V, c_new, c, q, POR, dt, inflow, theta=0.5)))
        c.x.array[:] = c_new.x.array
    xy = V.tabulate_dof_coordinates()
    exact = ogata_banks_flux(xy[:, 0], T_T, V_T, D_T)
    err = float(np.sqrt(dx * np.sum((c.x.array - exact) ** 2) / (m + 1) ** 2))
    keys, inv = np.unique(np.round(xy[:, 0], 10), return_inverse=True)
    spread = max(float(np.ptp(c.x.array[inv == i])) for i in range(len(keys)))
    return {"err": err, "spread": spread, "balance": balance, "c": c.x.array.copy()}


@pytest.fixture(scope="module")
def study3d():
    return [run_transport3d(n) for n in (25, 50, 100)]


def test_3d_transport_error_converges_like_the_2d_one(study3d):
    errs = np.array([r["err"] for r in study3d])
    assert np.all(np.diff(errs) < 0)
    assert errs[-1] < 6e-3                                   # numpy twin of the 3D scheme: 2.2e-2, 7.5e-3, 3.1e-3
    assert np.log(errs[-2] / errs[-1]) / np.log(2.0) > 0.8


def test_3d_transport_becomes_uniform_across_the_slab_as_the_mesh_is_refined(study3d):
    s = np.array([r["spread"] for r in study3d])
    assert np.all(np.diff(s) < 0)
    assert s[-1] < 3e-3 and s[0] / s[-1] > 15                # twin: 6.0e-2, 8.4e-3, 9.6e-4


def test_3d_salt_is_conserved_exactly_every_step(study3d):
    assert all(r["balance"] < 1e-9 for r in study3d)


def test_3d_finest_front_has_no_wiggles(study3d):
    c = study3d[-1]["c"]
    assert c.min() > -1e-3 and c.max() < 1.005


# ---------- C. the coupled Henry problem: 3D slab against 2D ----------

@pytest.fixture(scope="module")
def henry2d():
    sim = make_henry(nx=16, ny=8)
    run_to_steady(sim, dt=0.025, tmax=1.2, rate_tol=1e-3, maxit=60)
    return sim


@pytest.fixture(scope="module")
def henry3d():
    sim = make_henry3d(nx=16, nz=8, ny=2)
    history, reached = run_to_steady(sim, dt=0.025, tmax=1.2, rate_tol=1e-3, maxit=60)
    return sim, history, reached


def test_coupled_3d_reaches_steady_state_with_converged_picard_loops(henry3d):
    sim, history, reached = henry3d
    assert reached and all(h["converged"] for h in history)


def test_coupled_3d_water_and_salt_balances_close(henry3d):
    sim, history, reached = henry3d
    fl = water_fluxes(sim)
    q_total = sim.params["inflow"] * sim.width               # inflow per unit width times the slab width
    assert abs(fl["left"] + q_total) < 1e-6 * q_total
    assert abs(fl["left"] + fl["right"]) < 1e-6 * q_total
    assert max(abs(h["salt_residual"]) for h in history) < 1e-8


def test_coupled_3d_solution_hardly_depends_on_y(henry3d):
    sim, history, reached = henry3d
    assert y_spread(sim) < 0.15                              # judgement call on a coarse mesh; the benchmark shows it shrinking


def test_coupled_3d_toe_agrees_with_2d(henry2d, henry3d):
    sim3, history, reached = henry3d
    toe2, toe3 = toe_on_bottom(henry2d), toe_on_bottom(sim3)
    assert toe2 is not None and toe3 is not None
    assert 1.0 < toe3 < 1.5                                  # coarse mesh; MODFLOW 6 gives 1.196
    assert abs(toe3 - toe2) < 0.10                           # judgement call: two different coarse discretisations