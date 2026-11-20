import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import fem, mesh

from swi.mixed import solve_mixed_darcy, mass_balance
from swi.transport import transport_step, salt_balance


def facets_where(domain, marker):
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    return mesh.locate_entities_boundary(domain, fdim, marker)


def remaining_boundary_facets(domain, used):
    ext = mesh.exterior_facet_indices(domain.topology)
    return np.setdiff1d(ext, np.concatenate(used))


class CoupledSolver:
    """Variable-density flow (mixed RT x DG0) coupled to SUPG transport (P1) by Picard iteration.

    head_data   : list of (facets, fixed freshwater head)   -- as in solve_mixed_darcy
    noflow      : facets where q.n = 0
    inflow_data : list of (facets, inflow concentration)    -- as in transport_step
    c0          : initial normalised concentration, a function of x (numpy, shape (3, N))
    eps         : (rho_sea - rho_fresh) / rho_fresh
    flux_data   : optional list of (facets, q_field) with a prescribed flux -- as in solve_mixed_darcy
    weight      : None (Cartesian) or the radius r as a UFL expression (axisymmetric). In that case pass
                  K * r as K, and the flux q held by this solver is Q = r * (Darcy flux).
    """

    def __init__(self, domain, K, por, D, eps, head_data, noflow, inflow_data, c0,
                 flux_data=None, weight=None):
        self.domain, self.K, self.por, self.D, self.eps = domain, K, por, D, eps
        self.head_data, self.noflow, self.inflow_data = head_data, noflow, inflow_data
        self.flux_data = flux_data
        self.weight = weight
        self.V = fem.functionspace(domain, ("Lagrange", 1))
        self.c = fem.Function(self.V)
        self.c.interpolate(c0)
        self.q = None
        self.t = 0.0
        self.history = []

    def integral(self, expr):
        form = fem.form(expr * ufl.dx)
        return self.domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)

    def centroid(self):
        x = ufl.SpatialCoordinate(self.domain)
        m = self.integral(self.c)
        return [self.integral(self.c * x[i]) / m for i in range(self.domain.topology.dim)]

    def advance(self, dt, omega=1.0, theta=1.0, tol=1e-7, maxit=30):
        """One time step. Picard iteration:
             flow(c_iter) -> q ;  transport(q) -> c_new ;  c_iter <- omega c_new + (1 - omega) c_iter
        stopping when max|c_new - c_iter| < tol. Returns a dict of diagnostics (also kept in history).
        """
        c_old = self.c
        c_it = fem.Function(self.V)
        c_it.x.array[:] = c_old.x.array
        buoyancy = (lambda c: (self.eps, c)) if self.eps != 0 else (lambda c: None)

        residuals = []
        for k in range(1, maxit + 1):
            flow = solve_mixed_darcy(self.domain, self.K, 0.0, self.head_data, self.noflow,
                                     buoyancy=buoyancy(c_it), flux_data=self.flux_data)
            c_new = transport_step(self.V, c_old, flow["q"], self.por, self.D, dt,
                                   self.inflow_data, theta, weight=self.weight)
            r = float(np.max(np.abs(c_new.x.array - c_it.x.array)))
            residuals.append(r)
            if r < tol:
                break
            c_it.x.array[:] = omega * c_new.x.array + (1.0 - omega) * c_it.x.array

        q = flow["q"]
        self.q = q
        info = {
            "t": self.t + dt, "dt": dt, "iterations": k, "converged": residuals[-1] < tol,
            "residuals": residuals,
            "salt_residual": salt_balance(self.V, c_new, c_old, q, self.por, dt, self.inflow_data,
                                          theta, weight=self.weight),
            "water_imbalance": mass_balance(self.domain, q, 0.0)["max_cell_imbalance"],
            "max_q": float(np.max(np.abs(q.x.array))),
        }
        self.c.x.array[:] = c_new.x.array
        weighted_c = self.c if self.weight is None else self.weight * self.c
        info["salt_mass"] = self.por * self.integral(weighted_c)
        self.t += dt
        self.history.append(info)
        return info


def make_slumping_box(eps, nx=20, ny=10, Lx=2.0, H=1.0, K=864.0, por=0.35, D=0.57024):
    """Salt water in the left half of a box, fresh in the right half; head fixed (open) at the top.

    Heavy salt water should slump: sink, and spread along the bottom towards the fresh side.
    """
    pts = np.array([[0.0, 0.0], [Lx, H]])
    domain = mesh.create_rectangle(MPI.COMM_WORLD, pts, [nx, ny], mesh.CellType.triangle)
    top = facets_where(domain, lambda x: np.isclose(x[1], H))
    noflow = remaining_boundary_facets(domain, [top])
    mid = Lx / 2
    c0 = lambda x: np.where(x[0] < mid - 1e-12, 1.0, np.where(x[0] > mid + 1e-12, 0.0, 0.5))
    return CoupledSolver(domain, K, por, D, eps, head_data=[(top, 0.0)], noflow=noflow,
                         inflow_data=[(top, 0.0)], c0=c0)