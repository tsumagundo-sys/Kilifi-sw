import numpy as np
import pytest

from swi.well import Well, thiem_drawdown


@pytest.fixture(scope="module")
def screened():
    w = Well(nr=60, nz=20, K=10.0, b=20.0, Qw=20.0, rw=0.1, R=500.0, screen=(14.0, 19.0))
    return w, w.solve_steady()


def test_screen_delivers_the_pumping_rate(screened):
    w, res = screened
    assert w.discharge(res["q"], w.well) == pytest.approx(20.0, rel=1e-9)
    assert w.discharge(res["q"], w.outer) == pytest.approx(-20.0, rel=1e-9)


def test_far_field_matches_thiem(screened):
    w, res = screened
    r = w.centres()[:, 0]
    s = w.p["h0"] - w.cell_data(res["h"])
    far = r > 2 * w.p["b"]
    assert np.max(np.abs(s[far] - thiem_drawdown(r[far], w.p))) < 5e-4     # numpy twin: 3.3e-5 m


def test_drawdown_is_larger_than_thiem_at_the_screen_and_smaller_below_it(screened):
    w, res = screened
    c = w.centres()
    s = w.p["h0"] - w.cell_data(res["h"])
    near = c[:, 0] < 0.2
    at_screen = s[near & (c[:, 1] > 14.0) & (c[:, 1] < 19.0)].mean()
    below = s[near & (c[:, 1] < 5.0)].mean()
    thiem = thiem_drawdown(0.15, w.p)
    assert at_screen > 1.5 * thiem                         # twin: 0.274 m against Thiem 0.129 m
    assert below < thiem                                   # twin: 0.063 m


def test_default_screen_is_the_full_thickness():
    w = Well(nr=20, nz=2, screen=None)
    assert w.screen_interval == (0.0, w.p["b"])