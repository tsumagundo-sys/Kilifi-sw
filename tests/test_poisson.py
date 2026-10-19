import numpy as np
import pytest
from swi.poisson import convergence_study


@pytest.fixture(scope="module")
def study():
    # four meshes keep the test fast; each is solved only once for all tests below
    return convergence_study([8, 16, 32, 64])


def test_error_decreases_with_refinement(study):
    hs, errs, rates, slope = study
    assert np.all(np.diff(errs) < 0)


def test_fitted_slope_is_two(study):
    hs, errs, rates, slope = study
    assert abs(slope - 2.0) < 0.1


def test_every_local_rate_is_near_two(study):
    hs, errs, rates, slope = study
    assert np.all(rates > 1.9) and np.all(rates < 2.1)


def test_finest_error_is_small(study):
    hs, errs, rates, slope = study
    assert errs[-1] < 5e-4