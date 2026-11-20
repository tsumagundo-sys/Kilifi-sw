import numpy as np
import pytest
import ufl
from mpi4py import MPI
from dolfinx import mesh, fem
from scipy.optimize import brentq
from scipy.special import j0, j1, y0, y1

from swi.coupled import facets_where
from swi.transport import transport_step, salt_balance

RA, RB = 1.0, 2.0


def first_root():
    f = lambda lam: j1(lam * RA) * y1(lam * RB) - j1(lam * RB) * y1(lam * RA)
    xs = np.linspace(0.5, 6.0, 2000)
    v = f(xs)
    i = np.where(v[:-1] * v[1:] < 0)[0][0]
    return brentq(f, xs[i], xs[i + 1])


LAM = first_root()                                       # 3.1966
phi = lambda r: j0(LAM * r) * y1(LAM * RA) - y0(LAM * r) * j1(LAM * RA)   # zero slope at r = RA and r = RB


def annulus(n):
    pts = np.array([[RA, 0.0], [RB, 1.0]])
    return mesh.create_rectangle(MPI.COMM_WORLD, pts, [n, n], mesh.CellType.triangle)


# ---------- A. radial diffusion in a closed annulus: an exact Bessel eigenmode ----------

def run_eigenmode(n, D=0.5, tend=0.3, nsteps=60):
    domain = annulus(n)
    V = fem.functionspace(domain, ("Lagrange", 1))
    r = ufl.SpatialCoordinate(domain)[0]
    amp = 0.4 / np.max(np.abs(phi(np.linspace(RA, RB, 400))))
    c = fem.Function(V)
    c.interpolate(lambda x: 1.0 + amp * phi(x[0]))
    q = fem.Constant(domain, np.array([0.0, 0.0]))        # no flow
    dt = tend / nsteps

    def mass(f):
        return domain.comm.allreduce(fem.assemble_scalar(fem.form(r * f * ufl.dx)), op=MPI.SUM)

    m0, balance = mass(c), 0.0
    for _ in range(nsteps):
        c_new = transport_step(V, c, q, 1.0, D, dt, [], theta=0.5, weight=r)
        balance = max(balance, abs(salt_balance(V, c_new, c, q, 1.0, dt, [], theta=0.5, weight=r)))
        c.x.array[:] = c_new.x.array
    x = V.tabulate_dof_coordinates()
    exact = 1.0 + amp * phi(x[:, 0]) * np.exp(-D * LAM**2 * tend)
    return {"err": float(np.max(np.abs(c.x.array - exact))), "drift": abs(mass(c) - m0) / m0,
            "balance": balance}


@pytest.fixture(scope="module")
def eigenmode():
    return [run_eigenmode(n) for n in (8, 16, 32)]


def test_radial_diffusion_matches_the_exact_bessel_decay(eigenmode):
    e = np.array([r["err"] for r in eigenmode])
    assert np.all(np.diff(e) < 0)
    assert np.log(e[-2] / e[-1]) / np.log(2.0) > 1.5       # numpy twin of the scheme: rate 1.84
    assert e[-1] < 6e-4                                    # twin: 3.1e-3, 8.8e-4, 2.5e-4


def test_salt_is_conserved_in_the_axisymmetric_closed_system(eigenmode):
    assert all(r["drift"] < 1e-10 and r["balance"] < 1e-9 for r in eigenmode)


# ---------- B. manufactured solution with convergent radial flow ----------

def run_mms(n, D=0.5, Q0=1.0):
    domain = annulus(n)
    V = fem.functionspace(domain, ("Lagrange", 1))
    x = ufl.SpatialCoordinate(domain)
    r, z = x[0], x[1]
    cex = 1.0 + 0.5 * ufl.cos(ufl.pi * (r - 1.0)) * ufl.cos(ufl.pi * z)
    q = ufl.as_vector((-Q0, 0.0))                          # Q = r q: convergent radial flow, div Q = 0
    source = ufl.dot(q, ufl.grad(cex)) - ufl.div(D * r * ufl.grad(cex))
    outer = facets_where(domain, lambda xx: np.isclose(xx[0], RB))
    c_in = 1.0 - 0.5 * ufl.cos(ufl.pi * z)                 # the exact value on the outer boundary
    c = transport_step(V, fem.Function(V), q, 1.0, D, 1e8, [(outer, c_in)], theta=1.0,
                       weight=r, source=source)
    xy = V.tabulate_dof_coordinates()
    exact = 1.0 + 0.5 * np.cos(np.pi * (xy[:, 0] - 1.0)) * np.cos(np.pi * xy[:, 1])
    e = c.x.array - exact
    return float(np.max(np.abs(e))), float(np.sqrt(np.mean(e**2)))


@pytest.fixture(scope="module")
def mms():
    return [run_mms(n) for n in (8, 16, 32)]


def test_manufactured_solution_converges_at_second_order_in_rms(mms):
    rms = np.array([m[1] for m in mms])
    assert np.all(np.diff(rms) < 0)
    assert np.log(rms[-2] / rms[-1]) / np.log(2.0) > 1.7   # numpy twin: 2.13
    assert rms[-1] < 6e-4                                  # twin: 4.7e-3, 1.1e-3, 2.5e-4


def test_manufactured_solution_maximum_error_is_small(mms):
    assert mms[-1][0] < 4e-3                               # twin: 1.7e-2, 5.8e-3, 1.8e-3