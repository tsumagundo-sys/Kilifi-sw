import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem


def solve_flow_1d(n, L, K, h_left, h_right):
    """Steady 1D Darcy flow: -d/dx(K dh/dx) = 0, h(0)=h_left, h(L)=h_right.

    K is a number or a function of x (x has shape (3, N)), set per cell.
    Returns (x, h), with x sorted.
    """
    domain = mesh.create_interval(MPI.COMM_WORLD, n, [0.0, L])
    V = fem.functionspace(domain, ("Lagrange", 1))   # head: linear, continuous
    Q = fem.functionspace(domain, ("DG", 0))         # K: one constant value per cell

    Kf = fem.Function(Q)
    if callable(K):
        Kf.interpolate(K)
    else:
        Kf.interpolate(lambda x: np.full(x.shape[1], float(K)))

    left = mesh.locate_entities_boundary(domain, 0, lambda x: np.isclose(x[0], 0.0))
    right = mesh.locate_entities_boundary(domain, 0, lambda x: np.isclose(x[0], L))
    bcs = [
        fem.dirichletbc(default_scalar_type(h_left),
                        fem.locate_dofs_topological(V, 0, left), V),
        fem.dirichletbc(default_scalar_type(h_right),
                        fem.locate_dofs_topological(V, 0, right), V),
    ]

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(Kf * ufl.grad(u), ufl.grad(v)) * ufl.dx
    rhs = fem.Constant(domain, default_scalar_type(0.0)) * v * ufl.dx

    problem = LinearProblem(
        a, rhs, bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="flow1d_",
    )
    uh = problem.solve()

    x = V.tabulate_dof_coordinates()[:, 0]
    order = np.argsort(x)            # dof order is not guaranteed to follow position
    return x[order], uh.x.array[order]
