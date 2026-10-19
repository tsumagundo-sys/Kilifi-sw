import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem


def supg_tau(h, v, D):
    """Optimal 1D SUPG parameter: tau = h/(2|v|) * (coth(Pe) - 1/Pe), Pe = |v| h / (2 D)."""
    v = abs(v)
    Pe = v * h / (2.0 * D)
    if Pe < 1e-6:                       # small-Pe limit, avoids cancellation
        return h * h / (12.0 * D)
    return h / (2.0 * v) * (1.0 / np.tanh(Pe) - 1.0 / Pe)


def _node_dofs(domain, V, location):
    facets = mesh.locate_entities_boundary(domain, 0, location)
    return fem.locate_dofs_topological(V, 0, facets)


def solve_steady_ad_1d(n, L, v, D, c_left, c_right, supg=True):
    """Steady v c' - D c'' = 0 with Dirichlet values at both ends. Returns (x, c)."""
    domain = mesh.create_interval(MPI.COMM_WORLD, n, [0.0, L])
    V = fem.functionspace(domain, ("Lagrange", 1))
    bcs = [
        fem.dirichletbc(default_scalar_type(c_left),
                        _node_dofs(domain, V, lambda x: np.isclose(x[0], 0.0)), V),
        fem.dirichletbc(default_scalar_type(c_right),
                        _node_dofs(domain, V, lambda x: np.isclose(x[0], L)), V),
    ]
    tau = supg_tau(L / n, v, D) if supg else 0.0

    u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    ux, wx = ufl.grad(u)[0], ufl.grad(w)[0]
    # Galerkin terms plus the SUPG term; for P1 elements c_xx = 0 inside each element
    a = (v * ux * w + D * ux * wx + tau * v * v * ux * wx) * ufl.dx
    rhs = fem.Constant(domain, default_scalar_type(0.0)) * w * ufl.dx

    problem = LinearProblem(
        a, rhs, bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="steady_ad_",
    )
    uh = problem.solve()
    x = V.tabulate_dof_coordinates()[:, 0]
    order = np.argsort(x)
    return x[order], uh.x.array[order]


def solve_transient_ad_1d(n, nsteps, L=10.0, v=1.0, D=0.002, t_end=5.0,
                          theta=0.5, supg=True, c_in=1.0):
    """Transient c_t + v c_x = D c_xx, c(0,t) = c_in, c(x,0) = 0, free outflow at x = L.

    theta = 0.5 is Crank-Nicolson, theta = 1 is backward Euler. Returns (x, c at t_end).
    """
    domain = mesh.create_interval(MPI.COMM_WORLD, n, [0.0, L])
    V = fem.functionspace(domain, ("Lagrange", 1))
    inlet = _node_dofs(domain, V, lambda x: np.isclose(x[0], 0.0))
    bc = fem.dirichletbc(default_scalar_type(c_in), inlet, V)

    c_n = fem.Function(V)
    c_n.x.array[:] = 0.0
    c_n.x.array[inlet] = c_in            # initial state is consistent with the inlet value

    dt = fem.Constant(domain, default_scalar_type(t_end / nsteps))
    tau = supg_tau(L / n, v, D) if supg else 0.0

    ct, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    c_th = theta * ct + (1.0 - theta) * c_n
    c_th_x, wx = ufl.grad(c_th)[0], ufl.grad(w)[0]
    dcdt = (ct - c_n) / dt
    F = (dcdt * w + v * c_th_x * w + D * c_th_x * wx
         + tau * v * wx * (dcdt + v * c_th_x)) * ufl.dx     # last term: SUPG

    problem = LinearProblem(
        ufl.lhs(F), ufl.rhs(F), bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="transient_ad_",
    )
    for _ in range(nsteps):
        uh = problem.solve()
        c_n.x.array[:] = uh.x.array

    x = V.tabulate_dof_coordinates()[:, 0]
    order = np.argsort(x)
    return x[order], c_n.x.array[order]