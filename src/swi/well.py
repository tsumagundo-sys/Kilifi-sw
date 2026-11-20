import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from scipy.special import exp1

from swi.coupled import facets_where, remaining_boundary_facets
from swi.mixed import solve_mixed_darcy
from swi.transport import facet_measure

# Confined, fully penetrating well in a homogeneous aquifer (metres, days).
WELL = dict(K=10.0, b=10.0, Ss=1e-4, Qw=500.0, rw=0.1, R=2000.0, h0=0.0)


def thiem_drawdown(r, p=WELL):
    return p["Qw"] / (2 * np.pi * p["K"] * p["b"]) * np.log(p["R"] / r)


def theis_drawdown(r, t, p=WELL):
    T, S = p["K"] * p["b"], p["Ss"] * p["b"]
    return p["Qw"] / (4 * np.pi * T) * exp1(r**2 * S / (4 * T * t))


def theis_times(n):
    """0, then n + 1 times spaced geometrically from 1e-5 to 1 day.
    A multiple of 5 for n puts 0.01 and 0.1 day exactly on the grid."""
    return np.concatenate([[0.0], np.logspace(-5, 0, n + 1)])


class Well:
    """Axisymmetric section (x = radius, y = height) of an aquifer pumped through a screen at r = r_w.

    Unknowns are Q = r q (RT) and the head (DG0), from the same mixed solver as before with
    K -> K r and S_s -> r S_s. The head is held at h0 at r = R.

    screen = (z1, z2): the screened interval (default: the full thickness). Flux is imposed uniformly
    over the screen; the rest of the well face (the casing) is closed.
    """

    def __init__(self, nr=80, nz=2, screen=None, **overrides):
        p = {**WELL, **overrides}
        self.p = p
        z1, z2 = (0.0, p["b"]) if screen is None else screen
        self.screen_interval = (z1, z2)
        pts = np.array([[0.0, 0.0], [1.0, p["b"]]])
        d = mesh.create_rectangle(MPI.COMM_WORLD, pts, [nr, nz], mesh.CellType.triangle)
        d.geometry.x[:, 0] = p["rw"] * (p["R"] / p["rw"]) ** d.geometry.x[:, 0]     # log-spaced radii
        self.domain = d
        self.well = facets_where(
            d, lambda x: np.isclose(x[0], p["rw"]) & (x[1] >= z1 - 1e-9) & (x[1] <= z2 + 1e-9))
        self.outer = facets_where(d, lambda x: np.isclose(x[0], p["R"]))
        self.noflow = remaining_boundary_facets(d, [self.well, self.outer])         # casing, top and bottom
        self.r = ufl.SpatialCoordinate(d)[0]
        q_screen = p["Qw"] / (2 * np.pi * (z2 - z1))                                # Q = r q through the screen
        self.flux = lambda x: np.vstack((np.full(x.shape[1], -q_screen), np.zeros(x.shape[1])))

    def _solve(self, storage=None):
        p = self.p
        return solve_mixed_darcy(self.domain, p["K"] * self.r, 0.0, [(self.outer, p["h0"])],
                                 self.noflow, flux_data=[(self.well, self.flux)], storage=storage)

    def solve_steady(self):
        return self._solve()

    def _total(self, expr):
        return self.domain.comm.allreduce(fem.assemble_scalar(fem.form(expr)), op=MPI.SUM)

    def discharge(self, Q, facets):
        """Water leaving through the given boundary facets, in m^3/day (outward positive)."""
        ds = facet_measure(self.domain, [facets])
        n = ufl.FacetNormal(self.domain)
        return 2 * np.pi * self._total(ufl.dot(Q, n) * ds(1))

    def centres(self):
        tdim = self.domain.topology.dim
        n = self.domain.topology.index_map(tdim).size_local
        return mesh.compute_midpoints(self.domain, tdim, np.arange(n, dtype=np.int32))

    def cell_data(self, fn):
        tdim = self.domain.topology.dim
        n = self.domain.topology.index_map(tdim).size_local
        V = fn.function_space
        dofs = np.array([V.dofmap.cell_dofs(c)[0] for c in range(n)])
        return fn.x.array[dofs]

    def run_transient(self, times, snapshots=()):
        """Backward Euler from h = h0. Returns ({t: head in each cell}, water-balance residual of every step)."""
        p, d = self.p, self.domain
        h_old = fem.Function(fem.functionspace(d, ("DG", 0)))
        h_old.x.array[:] = p["h0"]
        dtc = fem.Constant(d, default_scalar_type(1.0))         # a Constant, so no recompilation as dt changes
        coef = p["Ss"] * self.r / dtc
        n = ufl.FacetNormal(d)
        ds_all = ufl.Measure("ds", domain=d)
        dx = ufl.Measure("dx", domain=d)
        snaps, residuals = {}, []
        for k in range(1, len(times)):
            dtc.value = times[k] - times[k - 1]
            res = self._solve(storage=(coef, h_old))
            # discrete water balance:  (boundary flux of Q) + integral of coef (h - h_old) = 0
            residuals.append(float(self._total(ufl.dot(res["q"], n) * ds_all)
                                   + self._total(coef * (res["h"] - h_old) * dx)))
            h_old.interpolate(res["h"])
            for t in snapshots:
                if abs(times[k] - t) < 1e-9 * t:
                    snaps[t] = self.cell_data(h_old)
        return snaps, residuals