import numpy as np
import ufl
from mpi4py import MPI
from basix.ufl import element, mixed_element
from dolfinx import fem, mesh, default_scalar_type
from dolfinx.fem.petsc import LinearProblem

from swi.meshing import make_mesh, face_marker
from swi.flow import _conductivity_function

LU_SOLVER = "mumps"      # direct solver that copes with saddle-point matrices


def _as_ufl(domain, value):
    """Wrap plain numbers as Constants so a zero never collapses a form."""
    if isinstance(value, (int, float)):
        return fem.Constant(domain, default_scalar_type(value))
    return value


def boundary_facets(domain):
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    return mesh.exterior_facet_indices(domain.topology)


def solve_mixed_darcy(domain, K, f, head_data, noflow_facets, buoyancy=None, flux_data=None, storage=None):
    """Steady Darcy flow  q = -K grad h,  div q = f  by the mixed RT x DG0 method.

    head_data     : list of (facet_indices, h_D); h_D is a number or a UFL expression.
    noflow_facets : facet indices where q.n = 0.
    flux_data     : list of (facet_indices, q_field); q_field is a function of x (shape (3, N))
                    returning the flux vector (shape (gdim, N)); its normal component is imposed.
    buoyancy      : None, or (eps, c) adding q = -K (grad h + eps c e_z).
    Every exterior facet must appear in exactly one of these.
    Returns a dict with the domain, the flux function q (RT) and the head function h (DG0).
    """
    tdim = domain.topology.dim
    fdim = tdim - 1
    if tdim < 2:
        raise ValueError("the mixed formulation needs a 2D or 3D mesh")
    domain.topology.create_connectivity(fdim, tdim)

    head_data = [(np.asarray(fa, dtype=np.int32), hd) for fa, hd in head_data if len(fa) > 0]
    if not head_data:
        raise ValueError("at least one fixed-head boundary is needed")
    noflow = np.asarray(noflow_facets, dtype=np.int32)
    flux_data = [(np.asarray(fa, dtype=np.int32), qf) for fa, qf in (flux_data or []) if len(fa) > 0]

    given = np.concatenate([fa for fa, _ in head_data] + [noflow] + [fa for fa, _ in flux_data])
    if len(np.unique(given)) != len(given):
        raise ValueError("a boundary facet was assigned to more than one condition")
    exterior = mesh.exterior_facet_indices(domain.topology)
    if set(given.tolist()) != set(exterior.tolist()):
        raise ValueError("every boundary facet needs a condition (head, no-flow or flux); "
                         "an unassigned facet would silently get head = 0")

    idx = np.concatenate([fa for fa, _ in head_data])
    tags = np.concatenate([np.full(len(fa), i + 1, dtype=np.int32)
                           for i, (fa, _) in enumerate(head_data)])
    order = np.argsort(idx)
    ft = mesh.meshtags(domain, fdim, idx[order], tags[order])
    ds = ufl.Measure("ds", domain=domain, subdomain_data=ft, metadata={"quadrature_degree": 6})
    dx = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 6})

    try:
        cell = domain.basix_cell()
    except AttributeError:                       # fallback for other dolfinx versions
        cell = domain.topology.cell_name()
    W = fem.functionspace(domain, mixed_element([element("RT", cell, 1), element("DG", cell, 0)]))

    K, f = _as_ufl(domain, K), _as_ufl(domain, f)
    n = ufl.FacetNormal(domain)
    (q, h), (r, s) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
    a = (ufl.inner(q, r) / K - h * ufl.div(r) - ufl.div(q) * s) * dx
    L = -f * s * dx
    if buoyancy is not None:
        eps, conc = buoyancy          # conc: normalised concentration as a UFL expression
        L = L - eps * conc * r[tdim - 1] * dx
    if storage is not None:
        coef, h_old = storage         # coef: UFL expression S_s r / dt ; h_old: DG0 head of the previous step
        a = a - coef * h * s * dx
        L = L - coef * h_old * s * dx
    for i, (_, hD) in enumerate(head_data):
        L = L - _as_ufl(domain, hD) * ufl.dot(r, n) * ds(i + 1)

    Qsp, _ = W.sub(0).collapse()
    bcs = []
    if len(noflow) > 0:
        q_zero = fem.Function(Qsp)               # zero flux
        dofs = fem.locate_dofs_topological((W.sub(0), Qsp), fdim, noflow)
        bcs.append(fem.dirichletbc(q_zero, dofs, W.sub(0)))
    for fa, q_field in flux_data:                # prescribed normal flux
        q_bc = fem.Function(Qsp)
        q_bc.interpolate(q_field)
        dofs = fem.locate_dofs_topological((W.sub(0), Qsp), fdim, fa)
        bcs.append(fem.dirichletbc(q_bc, dofs, W.sub(0)))

    problem = LinearProblem(
        a, L, bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": LU_SOLVER},
        petsc_options_prefix="mixed_",
    )
    wh = problem.solve()
    return {"domain": domain, "W": W, "q": wh.sub(0).collapse(), "h": wh.sub(1).collapse()}


# ---------- diagnostics ----------

def _cell_integrals(domain, expr):
    """Integral of expr over every cell (returned as one number per cell)."""
    D0 = fem.functionspace(domain, ("DG", 0))
    s = ufl.TestFunction(D0)
    vec = fem.assemble_vector(fem.form(expr * s * ufl.dx))
    if hasattr(vec, "array"):
        arr = vec.array
    elif hasattr(vec, "getArray"):
        arr = vec.getArray()
    else:
        arr = vec
    return np.asarray(arr)[: domain.topology.index_map(domain.topology.dim).size_local]


def normal_flux_jump(domain, q):
    """L2 norm over interior facets of the jump of the normal component of q."""
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim - 1, tdim)
    n = ufl.FacetNormal(domain)
    j = ufl.jump(q, n)
    val = fem.assemble_scalar(fem.form(j * j * ufl.dS))
    return float(np.sqrt(domain.comm.allreduce(val, op=MPI.SUM)))


def mass_balance(domain, q, f):
    f = _as_ufl(domain, f)
    n = ufl.FacetNormal(domain)
    cell_div = _cell_integrals(domain, ufl.div(q))
    cell_src = _cell_integrals(domain, f)
    outflow = domain.comm.allreduce(
        fem.assemble_scalar(fem.form(ufl.dot(q, n) * ufl.ds)), op=MPI.SUM)
    source = domain.comm.allreduce(
        fem.assemble_scalar(fem.form(f * ufl.dx)), op=MPI.SUM)
    return {
        "max_cell_imbalance": float(np.max(np.abs(cell_div - cell_src))),
        "global_imbalance": float(abs(outflow - source)),
        "net_outflow": float(outflow),
        "normal_flux_jump": normal_flux_jump(domain, q),
    }


def l2_error(domain, exact, approx):
    diff = exact - approx
    form = fem.form(ufl.inner(diff, diff) * ufl.dx(metadata={"quadrature_degree": 6}))
    return float(np.sqrt(domain.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)))


# ---------- manufactured problems on the unit square (K = 1) ----------

def solve_manufactured(kind, n):
    """kind 'sine':     h = sin(pi x) sin(pi y), f = 2 pi^2 h, h_D = 0
       kind 'harmonic': h = exp(pi x) sin(pi y), f = 0, h_D = h (non-zero boundary data)."""
    domain = mesh.create_unit_square(MPI.COMM_WORLD, n, n)
    x = ufl.SpatialCoordinate(domain)
    if kind == "sine":
        h_ex = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
        f, hD = 2 * ufl.pi**2 * h_ex, 0.0
    elif kind == "harmonic":
        h_ex = ufl.exp(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
        f, hD = 0.0, h_ex
    else:
        raise ValueError(kind)
    res = solve_mixed_darcy(domain, 1.0, f, [(boundary_facets(domain), hD)],
                            np.array([], dtype=np.int32))
    res["err_q"] = l2_error(domain, -ufl.grad(h_ex), res["q"])
    res["err_h"] = l2_error(domain, h_ex, res["h"])
    res["mass_balance"] = mass_balance(domain, res["q"], f)
    return res


def solve_p1_laplace(domain, g):
    """Ordinary P1 solution of -laplace(u) = 0, u = g on the whole boundary (g: numpy function of x).
    Used only to show that its flux is not conservative across element edges."""
    V = fem.functionspace(domain, ("Lagrange", 1))
    fdim = domain.topology.dim - 1
    dofs = fem.locate_dofs_topological(V, fdim, boundary_facets(domain))
    uD = fem.Function(V)
    uD.interpolate(g)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    problem = LinearProblem(
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx,
        fem.Constant(domain, default_scalar_type(0.0)) * v * ufl.dx,
        bcs=[fem.dirichletbc(uD, dofs)],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="p1ref_",
    )
    return problem.solve()


# ---------- config-driven entry point ----------

def solve_flow_mixed(cfg):
    """Config-driven version: faces under boundary.head get fixed heads, all other faces are no-flow."""
    mcfg = cfg["mesh"]
    domain = make_mesh(mcfg)
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    Kf = _conductivity_function(domain, cfg["conductivity"])

    head_data = []
    for face, value in cfg["boundary"]["head"].items():
        facets = mesh.locate_entities_boundary(domain, fdim, face_marker(face, mcfg["lengths"]))
        head_data.append((facets, value))
    exterior = mesh.exterior_facet_indices(domain.topology)
    noflow = np.setdiff1d(exterior, np.concatenate([fa for fa, _ in head_data]))

    res = solve_mixed_darcy(domain, Kf, 0.0, head_data, noflow)
    res["mass_balance"] = mass_balance(domain, res["q"], 0.0)

    ncells = domain.topology.index_map(tdim).size_local
    Hs = res["h"].function_space
    cell_dofs = np.array([Hs.dofmap.cell_dofs(c)[0] for c in range(ncells)])
    res["head_cell"] = res["h"].x.array[cell_dofs]
    res["midpoints"] = mesh.compute_midpoints(domain, tdim, np.arange(ncells, dtype=np.int32))
    res["n_cells"] = int(domain.topology.index_map(tdim).size_global)
    res["n_dofs"] = int(res["W"].dofmap.index_map.size_global * res["W"].dofmap.index_map_bs)
    return res