import numpy as np
import ufl
from dolfinx import fem, mesh, default_scalar_type
from dolfinx.fem.petsc import LinearProblem

from swi.meshing import make_mesh, face_marker


def _conductivity_function(domain, kcfg):
    Q = fem.functionspace(domain, ("DG", 0))      # one K value per cell
    Kf = fem.Function(Q)
    if kcfg["type"] == "uniform":
        value = kcfg["value"]
        Kf.interpolate(lambda x: np.full(x.shape[1], value))
    else:                                         # layers_x
        edges = np.array(kcfg["interfaces"])
        vals = np.array(kcfg["values"])
        Kf.interpolate(lambda x: vals[np.searchsorted(edges, x[0])])
    return Kf


def solve_flow(cfg):
    """Steady Darcy flow -div(K grad h) = 0 in 1D, 2D or 3D.

    Faces listed under boundary.head get fixed heads; every other face is no-flow.
    """
    mcfg = cfg["mesh"]
    domain = make_mesh(mcfg)
    V = fem.functionspace(domain, ("Lagrange", 1))
    Kf = _conductivity_function(domain, cfg["conductivity"])

    fdim = domain.topology.dim - 1
    bcs = []
    for face, value in cfg["boundary"]["head"].items():
        facets = mesh.locate_entities_boundary(domain, fdim, face_marker(face, mcfg["lengths"]))
        dofs = fem.locate_dofs_topological(V, fdim, facets)
        bcs.append(fem.dirichletbc(default_scalar_type(value), dofs, V))

    u, w = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(Kf * ufl.grad(u), ufl.grad(w)) * ufl.dx
    rhs = fem.Constant(domain, default_scalar_type(0.0)) * w * ufl.dx

    problem = LinearProblem(
        a, rhs, bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="flow_",
    )
    uh = problem.solve()

    tdim = domain.topology.dim
    return {
        "coords": V.tabulate_dof_coordinates(),
        "h": uh.x.array.copy(),
        "n_dofs": int(V.dofmap.index_map.size_global),
        "n_cells": int(domain.topology.index_map(tdim).size_global),
    }