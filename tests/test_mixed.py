import numpy as np
import pytest
import ufl
from mpi4py import MPI
from dolfinx import mesh

from swi.config import validate
from swi.mixed import (solve_manufactured, solve_flow_mixed, solve_mixed_darcy,
                       solve_p1_laplace, normal_flux_jump, l2_error)


# ---------- manufactured solutions: convergence and conservation ----------

@pytest.fixture(scope="module", params=["sine", "harmonic"])
def study(request):
    ns = [8, 16, 32, 64]
    return [solve_manufactured(request.param, n) for n in ns]


def _rates(values):
    return np.log(values[:-1] / values[1:]) / np.log(2.0)


def test_errors_decrease_and_converge_at_first_order(study):
    eq = np.array([r["err_q"] for r in study])
    eh = np.array([r["err_h"] for r in study])
    assert np.all(np.diff(eq) < 0) and np.all(np.diff(eh) < 0)
    assert 0.85 < _rates(eq)[-1] < 1.25       # flux: first order
    assert 0.85 < _rates(eh)[-1] < 1.25       # piecewise-constant head: first order


def test_every_cell_conserves_mass(study):
    for r in study:
        assert r["mass_balance"]["max_cell_imbalance"] < 1e-9


def test_global_balance_closes(study):
    for r in study:
        assert r["mass_balance"]["global_imbalance"] < 1e-9


def test_normal_flux_is_continuous_across_every_edge(study):
    for r in study:
        assert r["mass_balance"]["normal_flux_jump"] < 1e-9


def test_p1_flux_is_not_conservative_across_edges():
    r = solve_manufactured("harmonic", 8)
    domain = r["domain"]
    u1 = solve_p1_laplace(domain, lambda x: np.exp(np.pi * x[0]) * np.sin(np.pi * x[1]))
    assert r["mass_balance"]["normal_flux_jump"] < 1e-9
    assert normal_flux_jump(domain, -ufl.grad(u1)) > 1e-2


# ---------- layered conductivity through the config system ----------

@pytest.mark.parametrize("dim", [2, 3])
def test_layered_K_flux_is_exact(dim):
    lengths = [10.0, 2.0, 2.0][:dim]
    cells = [10, 2, 2][:dim]
    cfg = validate({
        "problem": "flow", "formulation": "mixed",
        "mesh": {"dimension": dim, "lengths": lengths, "cells": cells},
        "conductivity": {"type": "layers_x", "interfaces": [5.0], "values": [1.0, 0.1]},
        "boundary": {"head": {"left": 1.0, "right": 0.0}},
    })
    res = solve_flow_mixed(cfg)
    q0 = 1.0 / (5.0 / 1.0 + 5.0 / 0.1)               # exact flux in the x direction
    q_ex = ufl.as_vector([q0] + [0.0] * (dim - 1))
    rel = l2_error(res["domain"], q_ex, res["q"]) / (q0 * np.sqrt(np.prod(lengths)))
    assert rel < 1e-9
    assert res["head_cell"].min() > 0.0 and res["head_cell"].max() < 1.0
    assert res["mass_balance"]["max_cell_imbalance"] < 1e-10


# ---------- the guard against silent h = 0 ----------

def test_unassigned_boundary_facets_are_caught():
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    domain.topology.create_connectivity(1, 2)
    left = mesh.locate_entities_boundary(domain, 1, lambda x: np.isclose(x[0], 0.0))
    with pytest.raises(ValueError, match="every boundary facet"):
        solve_mixed_darcy(domain, 1.0, 0.0, [(left, 1.0)], np.array([], dtype=np.int32))