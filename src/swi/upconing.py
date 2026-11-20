import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem
from scipy.interpolate import LinearNDInterpolator

from swi.coupled import CoupledSolver, facets_where, remaining_boundary_facets
from swi.reference import crossing
from swi.transport import facet_measure

# A freshwater lens over salt water in a coastal sand aquifer, pumped through a screen at the top (metres, days).
UPCONE = dict(K=10.0, por=0.3, D=0.05, eps=0.0245, b=20.0, zi=8.0, z1=14.0, z2=19.0,
              rw=0.1, R=500.0, Qw=60.0)


def make_upconing(nr=30, nz=20, **overrides):
    """Axisymmetric well: x = radius (log-spaced from r_w to R), y = height.

    Initially salt water (c = 1) lies below z = zi and fresh water above. The head at r = R is the
    hydrostatic head of that stratification, and water entering there carries the same concentration.
    nz should make the screen ends (z1, z2) fall on mesh nodes.
    """
    p = {**UPCONE, **overrides}
    pts = np.array([[0.0, 0.0], [1.0, p["b"]]])
    d = mesh.create_rectangle(MPI.COMM_WORLD, pts, [nr, nz], mesh.CellType.triangle)
    d.geometry.x[:, 0] = p["rw"] * (p["R"] / p["rw"]) ** d.geometry.x[:, 0]
    screen = facets_where(d, lambda x: np.isclose(x[0], p["rw"]) & (x[1] >= p["z1"] - 1e-9)
                          & (x[1] <= p["z2"] + 1e-9))
    outer = facets_where(d, lambda x: np.isclose(x[0], p["R"]))
    noflow = remaining_boundary_facets(d, [screen, outer])                  # casing, top and bottom
    r, z = ufl.SpatialCoordinate(d)
    head_out = p["eps"] * ufl.max_value(0.0, p["zi"] - z) if p["eps"] != 0 else 0.0
    c_out = ufl.conditional(z < p["zi"], 1.0, 0.0)
    q_screen = p["Qw"] / (2 * np.pi * (p["z2"] - p["z1"]))                  # Q = r q through the screen
    flux = lambda x: np.vstack((np.full(x.shape[1], -q_screen), np.zeros(x.shape[1])))
    zi = p["zi"]
    c0 = lambda x: np.where(x[1] < zi - 1e-12, 1.0, np.where(x[1] > zi + 1e-12, 0.0, 0.5))
    sim = CoupledSolver(d, p["K"] * r, p["por"], p["D"], p["eps"],
                        head_data=[(outer, head_out)], noflow=noflow,
                        inflow_data=[(outer, c_out)], c0=c0, flux_data=[(screen, flux)], weight=r)
    sim.screen, sim.outer, sim.params = screen, outer, p
    return sim


def _total(domain, expr):
    return domain.comm.allreduce(fem.assemble_scalar(fem.form(expr)), op=MPI.SUM)


def interface_height(sim, radius=1.0, level=0.5):
    """z where the concentration crosses `level` along the vertical line r = radius (None if it does not)."""
    xy = sim.V.tabulate_dof_coordinates()[:, :2]
    f = LinearNDInterpolator(np.column_stack((np.log(xy[:, 0]), xy[:, 1])), sim.c.x.array)
    zz = np.linspace(1e-6, sim.params["b"] - 1e-6, 801)
    vals = f(np.full_like(zz, np.log(radius)), zz)
    return crossing(vals, zz, level)


def screen_discharge(sim):
    """Water pumped through the screen, in m^3/day."""
    ds = facet_measure(sim.domain, [sim.screen])
    n = ufl.FacetNormal(sim.domain)
    return 2 * np.pi * _total(sim.domain, ufl.dot(sim.q, n) * ds(1))


def pumped_concentration(sim):
    """Flux-weighted concentration of the water entering the screen (0 = fresh, 1 = seawater)."""
    ds = facet_measure(sim.domain, [sim.screen])
    n = ufl.FacetNormal(sim.domain)
    den = _total(sim.domain, ufl.dot(sim.q, n) * ds(1))
    if abs(den) < 1e-14:
        return 0.0
    return _total(sim.domain, ufl.dot(sim.q, n) * sim.c * ds(1)) / den


def run_upconing(sim, dt, t_end, tol=1e-7, maxit=40, report=0):
    """Advance to t_end. Returns a list of (t, interface height at r = 1 m, pumped concentration,
    Picard iterations, converged)."""
    series = []
    while sim.t < t_end - 1e-12:
        info = sim.advance(dt, tol=tol, maxit=maxit)
        series.append((sim.t, interface_height(sim), pumped_concentration(sim),
                       info["iterations"], info["converged"]))
        if report and len(series) % report == 0:
            t, zi, cp, its, ok = series[-1]
            print(f"  t = {t:6.2f} d  interface at r = 1 m: {zi}  pumped c = {cp:.4f}  iterations {its}")
    return series