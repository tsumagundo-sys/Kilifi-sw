import numpy as np
import pytest

from swi.calculator import FRESH_TDS_MG_L, run_simulation

# Coarse/short solver settings: these tests check the calculator wiring, not
# the solver accuracy (see tests/test_upconing.py for that).
FAST = dict(horizon_years=1, nr=12, nz=8)


def test_returns_yearly_salinity_starting_fresh():
    years, salinity, threshold, unsafe = run_simulation(500.0, 60.0, 10.0, **FAST)
    assert list(years) == [0, 1]
    assert threshold == 1000.0
    assert salinity[0] == FRESH_TDS_MG_L                      # screen starts in fresh water
    assert np.all(np.diff(salinity) >= -1.0)                   # not falling (numerical noise aside)
    assert np.all((0.0 <= salinity) & (salinity <= 35000.0))
    expected = 1 if salinity[-1] > threshold else None
    assert unsafe == expected


def test_more_pumping_draws_more_salt():
    _, low, _, _ = run_simulation(500.0, 60.0, 1.0, **FAST)
    _, high, _, _ = run_simulation(500.0, 60.0, 50.0, **FAST)
    assert high[-1] > low[-1]


def test_invalid_inputs_are_rejected_without_running_the_solver():
    for args in [(0.0, 60.0, 10.0), (500.0, 0.0, 10.0), (500.0, 60.0, -1.0)]:
        with pytest.raises(ValueError):
            run_simulation(*args, **FAST)
