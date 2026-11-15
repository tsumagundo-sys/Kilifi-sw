import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem
from scipy.interpolate import LinearNDInterpolator

from swi.coupled import CoupledSolver, facets_where, remaining_boundary_facets
from swi.transport import facet_measure
from swi.reference import isochlor_metrics

# Same inputs as the MODFLOW 6 Henry example in swi/reference.py (metres, days).
HENRY_FEM = dict(length=2.0, height=1.0, K=864.0, por=0.35, D=0.57024, eps=0.0245, inflow=5.7024)


def make_henry(nx=40, ny=20, diagonal="crossed", **overrides):
    """The classic Henry problem: fresh inflow on the left, seawater on the right, starting full of seawater."""
    p = {**HENRY_FEM, **overrides}
    Lx, H = p["length"], p["height"]
    pts = np.array([[0.0, 0.0], [Lx, H]])
    diag = mesh.DiagonalType.crossed if diagonal == "crossed" else mesh.DiagonalType.right
    domain = mesh.create_rectangle(MPI.COMM_WORLD, pts, [nx, ny], mesh.CellType.triangle, diagonal=diag)
    left = facets_where(domain, lambda x: np.isclose(x[0], 0.0))
    right = facets_where(domain, lambda x: np.isclose(x[0], Lx))
    noflow = remaining_boundary_facets(domain, [left, right])           # top and bottom
    z = ufl.SpatialCoordinate(domain)[1]
    sea_head = H + p["eps"] * (H - z)              # freshwater head of a seawater column, sea level at the top
    q_in = p["inflow"] / H                         # Darcy flux through the left face (m/day)
    inflow_flux = lambda x: np.vstack((np.full(x.shape[1], q_in), np.zeros(x.shape[1])))
    sim = CoupledSolver(domain, p["K"], p["por"], p["D"], p["eps"],
                        head_data=[(right, sea_head)], noflow=noflow,
                        inflow_data=[(left, 0.0), (right, 1.0)],
                        c0=lambda x: np.ones(x.shape[1]), flux_data=[(left, inflow_flux)])
    sim.left, sim.right, sim.params = left, right, p
    return sim


def run_to_steady(sim, dt, tmax=1.5, rate_tol=1e-3, tmin=0.2, tol=1e-7, maxit=60, theta=1.0, report=0):
    """Step with backward Euler until max|dc/dt| < rate_tol (per day). Returns (history, reached)."""
    reached = False
    while sim.t < tmax - 1e-12:
        before = sim.c.x.array.copy()
        info = sim.advance(dt, theta=theta, tol=tol, maxit=maxit)
        info["rate"] = float(np.max(np.abs(sim.c.x.array - before)) / dt)
        if report and len(sim.history) % report == 0:
            print(f"  step {len(sim.history):4d}  t = {sim.t:6.3f}  iterations {info['iterations']:3d}"
                  f"  max|dc/dt| = {info['rate']:.2e}  salt residual = {info['salt_residual']:.1e}")
        if info["rate"] < rate_tol and sim.t >= tmin:
            reached = True
            break
    return sim.history, reached


def boundary_water_flux(sim, facets):
    """Integral of q.n over the given boundary facets (outward positive)."""
    ds = facet_measure(sim.domain, [facets])
    n = ufl.FacetNormal(sim.domain)
    form = fem.form(ufl.dot(sim.q, n) * ds(1))
    return sim.domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)


def water_fluxes(sim):
    """Water leaving through the left face (negative = inflow) and through the sea face."""
    return {"left": boundary_water_flux(sim, sim.left), "right": boundary_water_flux(sim, sim.right)}


def sample_on_grid(sim, x, z):
    """The P1 concentration at the points (x[i], z[j]); returns an array shaped (len(z), len(x))."""
    pts = sim.V.tabulate_dof_coordinates()[:, :2]
    f = LinearNDInterpolator(pts, sim.c.x.array)
    X, Z = np.meshgrid(x, z)
    return f(X, Z)


def compare_with_reference(sim, ref_file="results/henry_reference_classic.npz"):
    """Sample the solution at the MODFLOW 6 cell centres and compare field and isochlors."""
    ref = np.load(ref_file)
    ours = sample_on_grid(sim, ref["x"], ref["z"])
    diff = ours - ref["c"]
    grid = {"x": ref["x"], "z": ref["z"]}
    return {
        "ours_grid": ours,
        "max_abs": float(np.max(np.abs(diff))),
        "rms": float(np.sqrt(np.mean(diff**2))),
        "ours": isochlor_metrics({"c": ours, **grid}),
        "reference": isochlor_metrics({"c": ref["c"], **grid}),
        "x": ref["x"], "z": ref["z"], "c_ref": ref["c"],
    }