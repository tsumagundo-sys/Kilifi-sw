import numpy as np
import pytest
from scipy.special import erfc
from mpi4py import MPI
from dolfinx import mesh

from swi.analytic import ogata_banks_flux
from swi.coupled import (CoupledSolver, make_slumping_box, facets_where,
                         remaining_boundary_facets)

EPS = 0.0245


# ---------- 1. uniform flow: flow solver + transport solver together (no density effect) ----------

@pytest.fixture(scope="module")
def pipeline():
    n, L, T, v, por, D = 50, 10.0, 3.0, 1.0, 0.35, 0.05
    H = 2 * L / n
    pts = np.array([[0.0, 0.0], [L, H]])
    domain = mesh.create_rectangle(MPI.COMM_WORLD, pts, [n, 2], mesh.CellType.triangle)
    left = facets_where(domain, lambda x: np.isclose(x[0], 0.0))
    right = facets_where(domain, lambda x: np.isclose(x[0], L))
    noflow = remaining_boundary_facets(domain, [left, right])
    K = 1.0
    drop = v * por * L / K                                 # head drop giving Darcy flux por * v
    sim = CoupledSolver(domain, K, por, D, 0.0, head_data=[(left, drop), (right, 0.0)],
                        noflow=noflow, inflow_data=[(left, 1.0)],
                        c0=lambda x: np.zeros(x.shape[1]))
    infos = [sim.advance(T / n, theta=0.5, tol=1e-9) for _ in range(n)]
    x = sim.V.tabulate_dof_coordinates()[:, 0]
    err = np.sqrt((L / n) * np.sum((sim.c.x.array - ogata_banks_flux(x, T, v, D)) ** 2) / 3)
    return err, infos


def test_flow_plus_transport_matches_the_exact_solution(pipeline):
    err, infos = pipeline
    assert err < 1.5e-2                                    # 1D prototype of the scheme: 7.2e-3


def test_decoupled_problem_converges_in_two_iterations(pipeline):
    err, infos = pipeline
    assert all(i["iterations"] == 2 and i["converged"] for i in infos)


def test_salt_balance_closes_with_the_computed_flow(pipeline):
    err, infos = pipeline
    assert max(abs(i["salt_residual"]) for i in infos) < 1e-9


# ---------- 2. stable column: salt should only diffuse; spurious flow must stay tiny ----------

@pytest.fixture(scope="module")
def column():
    H, yi, D, dt, nsteps = 1.0, 0.5, 0.57024, 0.0005, 20
    pts = np.array([[0.0, 0.0], [1.0, H]])
    # crossed diagonals make the mesh symmetric, so the profile stays uniform across x
    domain = mesh.create_rectangle(MPI.COMM_WORLD, pts, [2, 32], mesh.CellType.triangle,
                                   diagonal=mesh.DiagonalType.crossed)
    top = facets_where(domain, lambda x: np.isclose(x[1], H))
    noflow = remaining_boundary_facets(domain, [top])
    c0 = lambda x: np.where(x[1] < yi - 1e-12, 1.0, np.where(x[1] > yi + 1e-12, 0.0, 0.5))
    sim = CoupledSolver(domain, 864.0, 0.35, D, EPS, head_data=[(top, 0.0)], noflow=noflow,
                        inflow_data=[], c0=c0)
    mass0 = sim.integral(sim.c)
    infos = [sim.advance(dt) for _ in range(nsteps)]
    y = sim.V.tabulate_dof_coordinates()[:, 1]
    exact = 0.5 * erfc((y - yi) / (2 * np.sqrt(D * dt * nsteps)))
    return sim, infos, mass0, np.max(np.abs(sim.c.x.array - exact))


def test_stable_column_mixes_by_pure_diffusion(column):
    sim, infos, mass0, err = column
    assert err < 5e-3                         # numpy prototype of the same scheme: 2.5e-3 (default mesh: 1.0e-2)


def test_salt_balance_closes_in_the_stable_column(column):
    sim, infos, mass0, err = column
    assert max(abs(i["salt_residual"]) for i in infos) < 1e-8
    assert abs(sim.integral(sim.c) - mass0) < 1e-6 * mass0     # any drift is spurious flow through the open top


def test_spurious_flow_in_the_stable_column_is_tiny_next_to_real_buoyant_flow(column, coupled_run):
    sim, infos, mass0, err = column
    real_sim, real_infos = coupled_run
    q_column = max(i["max_q"] for i in infos)
    q_real = max(i["max_q"] for i in real_infos)
    assert all(i["converged"] and i["iterations"] <= 10 for i in infos)
    assert q_column < 0.05 * q_real           # a judgement call; see below


# ---------- 3. salt on the left, fresh on the right: the coupling must slump the salt ----------

def slump(eps, nsteps=4, dt=0.002):
    sim = make_slumping_box(eps)
    infos = [sim.advance(dt, tol=1e-6, maxit=40) for _ in range(nsteps)]
    return sim, infos


@pytest.fixture(scope="module")
def coupled_run():
    return slump(EPS)


@pytest.fixture(scope="module")
def plain_run():
    return slump(0.0)


def test_salt_slumps_down_and_towards_the_fresh_side(coupled_run, plain_run):
    (sc, ic), (sp, ip) = coupled_run, plain_run
    xc, yc = sc.centroid()
    xp, yp = sp.centroid()
    assert all(i["converged"] for i in ic)
    assert all(i["iterations"] == 2 for i in ip)           # no density effect: decoupled
    assert yc < yp - 0.02                                  # sinks (prototype after 4 steps: 0.432 vs 0.500)
    assert xc > xp + 0.03                                  # spreads right (prototype: 0.580 vs 0.502)


def test_balances_close_every_step_of_the_coupled_run(coupled_run):
    sim, infos = coupled_run
    assert max(abs(i["salt_residual"]) for i in infos) < 1e-8
    assert max(i["water_imbalance"] for i in infos) < 1e-8


# ---------- 4. the iteration controls ----------

def test_under_relaxation_reaches_the_same_answer():
    a, b = make_slumping_box(EPS), make_slumping_box(EPS)
    ia = a.advance(0.002, omega=1.0, tol=1e-7, maxit=80)
    ib = b.advance(0.002, omega=0.7, tol=1e-7, maxit=80)
    assert ia["converged"] and ib["converged"]
    assert np.max(np.abs(a.c.x.array - b.c.x.array)) < 1e-5


def test_loop_reports_when_it_does_not_converge():
    sim = make_slumping_box(EPS)
    info = sim.advance(0.002, tol=1e-12, maxit=2)
    assert info["converged"] is False and info["iterations"] == 2