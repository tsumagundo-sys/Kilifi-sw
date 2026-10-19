import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem


def solve_poisson(n):
    """Solve -laplace(u) = f on the unit square with u = 0 on the boundary.

    The exact solution is u = sin(pi x) sin(pi y), so f = 2 pi^2 u.
    Returns (h, L2 error) for an n x n mesh of triangles with P1 elements.
    """
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.triangle)
    V = fem.functionspace(domain, ("Lagrange", 1))

    x = ufl.SpatialCoordinate(domain)
    u_exact = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
    f = 2 * ufl.pi**2 * u_exact

    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    facets = mesh.exterior_facet_indices(domain.topology)
    dofs = fem.locate_dofs_topological(V, tdim - 1, facets)
    bc = fem.dirichletbc(default_scalar_type(0), dofs, V)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(f, v) * ufl.dx

    problem = LinearProblem(
        a, L, bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="poisson_",
    )
    uh = problem.solve()

    err_form = fem.form(
        ufl.inner(uh - u_exact, uh - u_exact)
        * ufl.dx(metadata={"quadrature_degree": 6})
    )
    err2 = domain.comm.allreduce(fem.assemble_scalar(err_form), op=MPI.SUM)
    return 1.0 / n, float(np.sqrt(err2))


def convergence_study(ns):
    """Solve on each mesh size in ns. Returns hs, errs, local rates, fitted slope."""
    results = [solve_poisson(n) for n in ns]
    hs = np.array([r[0] for r in results])
    errs = np.array([r[1] for r in results])
    rates = np.log(errs[:-1] / errs[1:]) / np.log(hs[:-1] / hs[1:])
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    return hs, errs, rates, slope