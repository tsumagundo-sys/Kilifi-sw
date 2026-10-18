import numpy as np
import ufl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem


def solve(n):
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
    return 1.0 / n, np.sqrt(err2)


if __name__ == "__main__":
    ns = [8, 16, 32, 64, 128]
    hs, errs = zip(*[solve(n) for n in ns])
    hs, errs = np.array(hs), np.array(errs)

    rates = np.log(errs[:-1] / errs[1:]) / np.log(hs[:-1] / hs[1:])
    slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]

    print(f"{'h':>10} {'L2 error':>14} {'local rate':>12}")
    for i, (h, e) in enumerate(zip(hs, errs)):
        r = f"{rates[i-1]:.3f}" if i > 0 else "-"
        print(f"{h:10.5f} {e:14.6e} {r:>12}")
    print(f"\nFitted slope: {slope:.3f}  (expected 2.0)")

    plt.figure(figsize=(5, 4))
    plt.loglog(hs, errs, "o-", label="P1 L2 error")
    plt.loglog(hs, errs[0] * (hs / hs[0]) ** 2, "k--", label="slope 2")
    plt.xlabel("h"); plt.ylabel("L2 error")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(); plt.title(f"Poisson convergence (slope {slope:.2f})")
    plt.tight_layout()
    plt.savefig("results/poisson_convergence.png", dpi=150)

    assert abs(slope - 2.0) < 0.1, "Convergence rate is not 2"
