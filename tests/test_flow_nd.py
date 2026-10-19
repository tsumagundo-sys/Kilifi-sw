import numpy as np
import pytest
from swi.config import validate
from swi.flow import solve_flow
from swi.flow1d import solve_flow_1d

UNI = {"type": "uniform", "value": 1e-3}
LAY = {"type": "layers_x", "interfaces": [50.0], "values": [1e-3, 1e-4]}
HEADS = {"left": 5.0, "right": 2.0}


def make(dim, lengths, cells, K, heads=HEADS):
    return validate({"problem": "flow",
                     "mesh": {"dimension": dim, "lengths": lengths, "cells": cells},
                     "conductivity": K, "boundary": {"head": heads}})


def layered_exact(x, L=100.0, K1=1e-3, K2=1e-4, hL=5.0, hR=2.0):
    q = (hL - hR) / ((L / 2) / K1 + (L / 2) / K2)
    h_int = hL - q * (L / 2) / K1
    return np.where(x <= L / 2, hL - q * x / K1, h_int - q * (x - L / 2) / K2)


@pytest.mark.parametrize("dim,lengths,cells", [
    (1, [100.0], [8]),
    (2, [100.0, 20.0], [8, 3]),
    (3, [100.0, 20.0, 10.0], [6, 2, 2]),
])
def test_uniform_K_gives_a_straight_line_in_any_dimension(dim, lengths, cells):
    res = solve_flow(make(dim, lengths, cells, UNI))
    exact = 5.0 + (2.0 - 5.0) * res["coords"][:, 0] / 100.0
    assert np.max(np.abs(res["h"] - exact)) < 1e-9


@pytest.mark.parametrize("dim,lengths,cells", [
    (1, [100.0], [40]),
    (2, [100.0, 20.0], [40, 4]),
])
def test_layered_K_matches_the_exact_answer(dim, lengths, cells):
    res = solve_flow(make(dim, lengths, cells, LAY))
    assert np.max(np.abs(res["h"] - layered_exact(res["coords"][:, 0]))) < 1e-9


def test_2d_answer_equals_1d_answer():
    r1 = solve_flow(make(1, [100.0], [40], LAY))
    r2 = solve_flow(make(2, [100.0, 20.0], [40, 4], LAY))
    bottom = np.isclose(r2["coords"][:, 1], 0.0)          # the y = 0 edge of the 2D mesh
    x2, h2 = r2["coords"][bottom, 0], r2["h"][bottom]
    x1, h1 = r1["coords"][:, 0], r1["h"]
    o1, o2 = np.argsort(x1), np.argsort(x2)
    assert np.allclose(x1[o1], x2[o2])
    assert np.max(np.abs(h1[o1] - h2[o2])) < 1e-9


def test_new_solver_matches_the_verified_1d_solver():
    xo, ho = solve_flow_1d(40, 100.0, lambda x: np.where(x[0] < 50.0, 1e-3, 1e-4), 5.0, 2.0)
    res = solve_flow(make(1, [100.0], [40], LAY))
    o = np.argsort(res["coords"][:, 0])
    assert np.allclose(res["coords"][o, 0], xo)
    assert np.max(np.abs(res["h"][o] - ho)) < 1e-10