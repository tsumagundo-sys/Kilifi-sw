import shutil
import numpy as np
import pytest

pytest.importorskip("flopy")
from swi.reference import run_henry, isochlor_metrics, find_mf6

pytestmark = pytest.mark.skipif(not (shutil.which("mf6") or __import__("os").environ.get("MF6_EXE")),
                                reason="mf6 executable not available")


@pytest.fixture(scope="module")
def henry(tmp_path_factory):
    return run_henry(tmp_path_factory.mktemp("henry_a"))


def test_concentration_stays_between_fresh_and_sea(henry):
    assert henry["c"].min() > -0.01 and henry["c"].max() < 1.01


def test_water_balance_closes(henry):
    inflow = henry["params"]["inflow"]
    assert henry["inflow_budget"] == pytest.approx(inflow, rel=1e-6)
    assert -henry["ghb_budget"] == pytest.approx(inflow, rel=1e-3)


def test_salt_wedge_toe_matches_recorded_reference(henry):
    m = isochlor_metrics(henry)
    assert m[0.5]["toe_bottom_x"] == pytest.approx(1.196, abs=0.03)
    assert m[0.25]["toe_bottom_x"] < m[0.5]["toe_bottom_x"] < m[0.75]["toe_bottom_x"]


def test_wedge_is_a_wedge(henry):
    # bottom layer is saltier than the top layer at every x, and concentration rises towards the sea
    c = henry["c"]
    assert np.all(c[-1, :] >= c[0, :] - 1e-9)
    assert np.all(np.diff(c[-1, :]) >= -1e-3)


def test_halving_the_inflow_moves_the_toe_inland(tmp_path):
    a = isochlor_metrics(run_henry(tmp_path / "a"))[0.5]["toe_bottom_x"]
    b = isochlor_metrics(run_henry(tmp_path / "b", inflow=2.851))[0.5]["toe_bottom_x"]
    assert b < a - 0.3