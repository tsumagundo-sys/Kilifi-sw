import math

import numpy as np
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem, default_scalar_type
from dolfinx.fem.petsc import LinearProblem


def facet_measure(domain, groups):
    """ds measure whose subdomain i + 1 is the facet group groups[i] (groups must not overlap)."""
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    idx = np.concatenate([np.asarray(g, dtype=np.int32) for g in groups])
    if len(np.unique(idx)) != len(idx):
        raise ValueError("a boundary facet appears in more than one inflow group")
    tags = np.concatenate([np.full(len(g), i + 1, dtype=np.int32) for i, g in enumerate(groups)])
    order = np.argsort(idx)
    ft = mesh.meshtags(domain, fdim, idx[order], tags[order])
    return ufl.Measure("ds", domain=domain, subdomain_data=ft, metadata={"quadrature_degree": 4})


def element_size(domain):
    """Edge length of the equal-volume corner simplex: (d! * cell volume)^(1/d)."""
    d = domain.topology.dim
    return (float(math.factorial(d)) * ufl.CellVolume(domain)) ** (1.0 / d)


def transport_step(V, c_old, q, por, D, dt, inflow_data, theta=1.0, weight=None, source=None):
    """One step of  por*c_t + q.grad(c) = por*D*laplace(c)  with SUPG stabilisation.

    q           : Darcy flux (a mass-conservative RT function, or a UFL vector), div q = 0
    inflow_data : list of (facet_indices, c_in). Where q.n < 0 on these facets the inflowing
                  water carries concentration c_in (a number or a UFL expression; flux-type
                  condition, imposed weakly); elsewhere the boundary is a free outflow or a wall.
    theta       : 1 = backward Euler, 0.5 = Crank-Nicolson.
    weight      : None for a Cartesian problem. For an axisymmetric (r, z) problem pass the
                  radius r (a UFL expression); q is then Q = r * (Darcy flux) and the equation is
                      r c_t + (Q/por).grad(c) - div(D r grad(c)) = source.
    source      : optional UFL right-hand side (for manufactured-solution tests).
    Returns the new concentration as a Function in V.
    """
    domain = V.mesh
    dtc = fem.Constant(domain, default_scalar_type(dt))
    wt = 1.0 if weight is None else weight
    uq = q / por                                             # pore velocity (Cartesian) or r * pore velocity
    u = uq / wt                                              # the physical pore velocity
    c, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    c_th = theta * c + (1.0 - theta) * c_old
    grad_c = ufl.grad(c_th)

    h = element_size(domain)
    umag = ufl.sqrt(ufl.dot(u, u))
    tau = 1.0 / ufl.sqrt((2.0 / dtc) ** 2 + (2.0 * umag / h) ** 2 + 9.0 * (4.0 * D / h**2) ** 2)

    dcdt = (c - c_old) / dtc
    F = (wt * dcdt * w + ufl.dot(uq, grad_c) * w + D * wt * ufl.dot(grad_c, ufl.grad(w))) * ufl.dx
    residual = dcdt + ufl.dot(u, grad_c)                     # SUPG residual (second derivatives vanish for P1)
    if source is not None:
        F -= source * w * ufl.dx
        residual = residual - source / wt
    F += tau * ufl.dot(uq, ufl.grad(w)) * residual * ufl.dx  # SUPG

    if inflow_data:
        ds = facet_measure(domain, [g for g, _ in inflow_data])
        n = ufl.FacetNormal(domain)
        un = ufl.dot(uq, n)
        u_in = 0.5 * (un - abs(un))                          # min(u.n, 0): nonzero only on inflow
        for i, (_, c_in) in enumerate(inflow_data):
            F += u_in * (c_in - c_th) * w * ds(i + 1)

    problem = LinearProblem(
        ufl.lhs(F), ufl.rhs(F), bcs=[],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="transport_",
    )
    uh = problem.solve()
    c_new = fem.Function(V)
    c_new.x.array[:] = uh.x.array
    return c_new


def salt_balance(V, c_new, c_old, q, por, dt, inflow_data, theta=1.0, weight=None):
    """Residual of  d/dt integral(por [r] c) + (salt flux through the whole boundary) = 0.

    Boundary flux = integral of (q.n) c over every boundary facet, except that on the inflow
    groups the inflowing water carries c_in instead of the interior value. It should be zero
    to solver accuracy: the scheme conserves salt exactly (per 2 pi in the axisymmetric case).
    """
    domain = V.mesh
    fdim = domain.topology.dim - 1
    domain.topology.create_connectivity(fdim, domain.topology.dim)
    wt = 1.0 if weight is None else weight
    n = ufl.FacetNormal(domain)
    qn = ufl.dot(q, n)
    q_in = 0.5 * (qn - abs(qn))
    c_th = theta * c_new + (1.0 - theta) * c_old

    def total(expr):
        return domain.comm.allreduce(fem.assemble_scalar(fem.form(expr)), op=MPI.SUM)

    ds_all = ufl.Measure("ds", domain=domain, metadata={"quadrature_degree": 4})
    flux = total(qn * c_th * ds_all)
    if inflow_data:
        ds = facet_measure(domain, [g for g, _ in inflow_data])
        for i, (_, c_in) in enumerate(inflow_data):
            flux += total(q_in * (c_in - c_th) * ds(i + 1))
    storage = por * total(wt * (c_new - c_old) * ufl.dx) / dt
    return float(storage + flux)