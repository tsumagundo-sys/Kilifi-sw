import numpy as np
import pytest
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem

from swi.mixed import solve_mixed_darcy, l2_error, mass_balance, boundary_facets

EPS = 0.0245     # (rho_sea - rho_fresh) / rho_fresh in the Henry reference (0.7 * 35 / 1000)


def box(nx, ny, Lx, H):
    pts = np.array([[0.0, 0.0], [Lx, H]])
    return mesh.create_rectangle(MPI.COMM_WORLD, pts, [nx, ny], mesh.CellType.triangle)


def top_and_noflow(domain, H):
    """Head fixed on the top face; every other boundary facet is no-flow."""
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    top = mesh.locate_entities_boundary(domain, tdim - 1, lambda x: np.isclose(x[1], H))
    ext = mesh.exterior_facet_indices(domain.topology)
    return top, np.setdiff1d(ext, top)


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


# ---------- A. hydrostatic column ----------

def exact_head(y, salt, yi, H, eps):
    # dh/dy = -eps * c with h = 0 at the top, so h(y) = eps * (integral of c from y to H)
    if salt == "below":
        return eps * np.maximum(0.0, yi - y)
    return eps * (H - np.maximum(y, yi))


def column(salt, yi=0.5, H=1.0, Lx=1.0):
    domain = box(2, 8, Lx, H)                     # the interface lies on a mesh line
    if salt == "below":
        cfun = dg0(domain, lambda x: np.where(x[1] < yi, 1.0, 0.0))
    else:
        cfun = dg0(domain, lambda x: np.where(x[1] > yi, 1.0, 0.0))
    top, noflow = top_and_noflow(domain, H)
    res = solve_mixed_darcy(domain, 1.0, 0.0, [(top, 0.0)], noflow, buoyancy=(EPS, cfun))
    return domain, res, yi, H


@pytest.mark.parametrize("salt", ["below", "above"])
def test_hydrostatic_column_has_no_flow_and_the_exact_head(salt):
    domain, res, yi, H = column(salt)
    assert np.max(np.abs(res["q"].x.array)) < 1e-10          # nothing moves
    y = midpoints(domain)[:, 1]
    err = np.max(np.abs(cell_values(domain, res["h"]) - exact_head(y, salt, yi, H, EPS)))
    assert err < 1e-10                                         # and the head profile is hydrostatic


def test_salty_water_raises_the_freshwater_head_at_depth():
    domain, res, yi, H = column("below")
    h = cell_values(domain, res["h"])
    y = midpoints(domain)[:, 1]
    assert np.all(h[y < 0.1] > 0.009)                          # about eps * 0.45 = 0.011 at the bottom
    assert np.all(np.abs(h[y > 0.55]) < 1e-10)                 # fresh water above the interface: flat head


# ---------- B. manufactured solution with buoyancy ----------

def manufactured(n, eps=2.0):
    """h = sin(pi x) sin(pi y), c = x + y, K = 1; q = -(grad h + eps c e_y), f = div q."""
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    x = ufl.SpatialCoordinate(domain)
    h_ex = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
    c_ex = x[0] + x[1]
    q_ex = -(ufl.grad(h_ex) + eps * c_ex * ufl.as_vector([0.0, 1.0]))
    f = 2 * ufl.pi**2 * h_ex - eps                  # div q_ex, because d(c_ex)/dy = 1
    res = solve_mixed_darcy(domain, 1.0, f, [(boundary_facets(domain), 0.0)],
                            np.array([], dtype=np.int32), buoyancy=(eps, c_ex))
    return {
        "err_q": l2_error(domain, q_ex, res["q"]),
        "err_h": l2_error(domain, h_ex, res["h"]),
        "imbalance": mass_balance(domain, res["q"], f)["max_cell_imbalance"],
    }


@pytest.fixture(scope="module")
def study():
    return [manufactured(n) for n in (8, 16, 32, 64)]


def test_errors_decrease_and_converge_at_first_order(study):
    for key in ("err_q", "err_h"):
        e = np.array([r[key] for r in study])
        assert np.all(np.diff(e) < 0)
        rate = np.log(e[-2] / e[-1]) / np.log(2.0)
        assert 0.85 < rate < 1.25


def test_mass_is_conserved_in_every_cell_with_buoyancy(study):
    assert all(r["imbalance"] < 1e-9 for r in study)


# ---------- C. salt on the left, fresh on the right ----------

def test_flow_at_depth_goes_from_the_salt_side_towards_the_fresh_side():
    Lx, H = 2.0, 1.0
    domain = box(40, 20, Lx, H)
    cfun = dg0(domain, lambda x: np.where(x[0] < Lx / 2, 1.0, 0.0))
    top, noflow = top_and_noflow(domain, H)
    res = solve_mixed_darcy(domain, 1.0, 0.0, [(top, 0.0)], noflow, buoyancy=(EPS, cfun))

    x = ufl.SpatialCoordinate(domain)
    lower = ufl.conditional(x[1] < 0.5, 1.0, 0.0)              # the lower half of the depth
    form = fem.form(res["q"][0] * lower * ufl.dx(metadata={"quadrature_degree": 6}))
    flux = domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)

    assert 0.004 < flux < 0.008                                # positive = towards the fresh (right) side
    assert mass_balance(domain, res["q"], 0.0)["max_cell_imbalance"] < 1e-10