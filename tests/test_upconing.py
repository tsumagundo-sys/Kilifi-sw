import numpy as np
import pytest

from swi.upconing import make_upconing, run_upconing, screen_discharge

ZI = 8.0


@pytest.fixture(scope="module")
def runs():
    cases = {"density": dict(Qw=60.0), "passive": dict(Qw=60.0, eps=0.0), "rest": dict(Qw=0.0)}
    out = {}
    for name, kw in cases.items():
        sim = make_upconing(**kw)
        out[name] = (sim, run_upconing(sim, dt=0.5, t_end=10.0))
    return out


def test_every_run_converges_and_conserves_water_and_salt(runs):
    for name, (sim, series) in runs.items():
        assert all(s[4] for s in series)
        assert max(abs(h["salt_residual"]) for h in sim.history) < 1e-8
        assert max(h["water_imbalance"] for h in sim.history) < 1e-8


def test_the_screen_pumps_exactly_the_requested_rate(runs):
    sim, series = runs["density"]
    assert screen_discharge(sim) == pytest.approx(60.0, rel=1e-8)


def test_pumping_raises_the_interface_and_buoyancy_resists_it(runs):
    zd = runs["density"][1][-1][1]
    zp = runs["passive"][1][-1][1]
    assert 1.0 < zd - ZI < 3.5                             # finite-volume twin after 10 d: about 2.3 m
    assert zp - zd > 0.3                                   # twin: a passive tracer rises about 1 m more


def test_pumped_water_is_fresher_with_density_than_without(runs):
    cd = [s[2] for s in runs["density"][1]]
    cp = runs["passive"][1][-1][2]
    assert cp > 0.002 and cp > cd[-1]                      # twin: 0.047 against 0.030
    assert all(np.diff(cd) > -1e-4)                        # salinity does not fall while pumping


def test_stratified_aquifer_rests_without_pumping(runs):
    sim, series = runs["rest"]
    assert abs(series[-1][1] - ZI) < 0.25
    assert abs(series[-1][2]) < 1e-3


def test_decoupled_passive_run_needs_exactly_two_picard_iterations(runs):
    assert all(s[3] == 2 for s in runs["passive"][1])