import numpy as np
import pytest
import ufl

from swi.mixed import l2_error
from swi.well import Well, thiem_drawdown, theis_drawdown, theis_times


# ---------- Thiem (steady) ----------

@pytest.fixture(scope="module")
def steady():
    w = Well()
    return w, w.solve_steady()


def test_thiem_flux_field_is_exact(steady):
    w, res = steady
    p = w.p
    q_screen = p["Qw"] / (2 * np.pi * p["b"])
    area = (p["R"] - p["rw"]) * p["b"]
    err = l2_error(w.domain, ufl.as_vector((-q_screen, 0.0)), res["q"])
    assert err < 1e-9 * q_screen * np.sqrt(area)           # numpy twin of the scheme: 4e-13 absolute


def test_pumping_rate_is_delivered_and_comes_from_the_outer_boundary(steady):
    w, res = steady
    assert w.discharge(res["q"], w.well) == pytest.approx(w.p["Qw"], rel=1e-9)
    assert w.discharge(res["q"], w.outer) == pytest.approx(-w.p["Qw"], rel=1e-9)


def test_thiem_drawdown_matches_the_analytical_solution(steady):
    w, res = steady
    r = w.centres()[:, 0]
    s = w.p["h0"] - w.cell_data(res["h"])
    assert np.max(np.abs(s - thiem_drawdown(r, w.p))) < 1e-3     # numpy twin: 3.5e-4 m
    assert s.max() > 7.0                                         # about 7.8 m in the cells next to the well


# ---------- Theis (transient) ----------

@pytest.fixture(scope="module")
def theis_study():
    out = {}
    for n in (60, 120, 240):
        w = Well()
        snaps, residuals = w.run_transient(theis_times(n), snapshots=(1e-2, 1e-1, 1.0))
        r = w.centres()[:, 0]
        errs = {t: float(np.max(np.abs((w.p["h0"] - h) - theis_drawdown(r, t, w.p)))) for t, h in snaps.items()}
        out[n] = {"errs": errs, "residual": max(abs(x) for x in residuals), "r": r,
                  "s_end": w.p["h0"] - snaps[1.0]}
    return out


def test_theis_drawdown_matches_the_analytical_solution(theis_study):
    for t, e in theis_study[120]["errs"].items():
        assert e < 0.02                                          # numpy twin: 0.0096, 0.0092, 0.0091 m
    for t, e in theis_study[240]["errs"].items():
        assert e < 0.01                                          # numpy twin: 0.0049, 0.0045, 0.0045 m


def test_theis_error_is_first_order_in_the_time_step(theis_study):
    e = {n: theis_study[n]["errs"][1.0] for n in (60, 120, 240)}
    assert 1.7 < e[60] / e[120] < 2.3
    assert 1.7 < e[120] / e[240] < 2.3


def test_theis_water_balance_closes_every_step(theis_study):
    assert all(theis_study[n]["residual"] < 1e-8 for n in (60, 120, 240))   # numpy twin: 3e-12


def test_far_field_is_undisturbed_after_one_day(theis_study):
    d = theis_study[240]
    assert np.max(d["s_end"][d["r"] > 1500.0]) < 0.01