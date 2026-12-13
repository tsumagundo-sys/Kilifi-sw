# calculator.py
"""Adapter between the Streamlit app and the coupled variable-density solver.

The app needs one number per year (salinity at the well screen); the solver
works in-process: ``make_upconing()`` builds a ``CoupledSolver`` (mixed
RT x DG0 flow coupled to SUPG transport by Picard iteration, see
``swi.coupled``), ``pumped_series()`` steps it through the requested years
and ``pumped_concentration()`` converts its normalised concentration
(0 = fresh, 1 = seawater) at the screen into a seawater fraction.

``swi.runner``/``swi.config`` are deliberately *not* used here: they are the
batch path (a config.yaml in, results.json + fields.npz out, currently
``flow``/``transport_1d``/``upconing``) meant for reproducible command-line
runs, whereas a button click wants the answer in memory. The same solver is
available through that path by adding an ``upconing`` section to a config.

How the three app inputs map onto the axisymmetric upconing model
(z = 0 at bedrock, z = b at the water table; defaults for K, porosity,
dispersion, density contrast and well radius are the UPCONE values):

    pumping_rate_m3day -> Qw          the screen discharge (exact)
    depth_m            -> b           aquifer thickness, with the screen in
                                      its upper fresh lens (z1..z2 = 75%..94% of b,
                                      aligned to mesh lines for nz = 16)
    distance_m         -> R           outer radius, where the hydrostatic
                                      sea/fresh stratification is imposed, and
                                      the interface height zi (below)

The solver has no notion of "distance to coast" beyond R, so the initial
interface is also raised towards the coast (thinner fresh lens, smaller
screen-to-interface gap), decaying inland over ~1500 m:

    zi = b * (0.25 + 0.30 * exp(-distance_m / 1500))

This is a simplified site model for the app, not a calibrated Kilifi model:
K, porosity and dispersion stay at the UPCONE defaults.
"""
import math

import numpy as np

from swi.upconing import UPCONE, make_upconing, pumped_series

FRESH_TDS_MG_L = 200.0        # background fresh groundwater
SEA_TDS_MG_L = 35000.0        # seawater TDS; normalised c = 1
THRESHOLD_MG_L = 1000.0       # irrigation limit used by the app
DAYS_PER_YEAR = 365.25


def run_simulation(distance_m, depth_m, pumping_rate_m3day,
                   horizon_years=15, nr=20, nz=16, dt_max_days=90.0):
    """Run the coupled solver and sample pumped salinity once a year.

    Returns (years, salinity_mg_l, threshold_mg_l, years_until_unsafe) --
    the tuple app.py plots, where years_until_unsafe is the first whole
    year above the threshold, or None if it stays safe for the horizon.
    nr/nz/dt_max_days are solver-quality knobs (the app defaults trade a
    little accuracy for a ~30 s run; tests pass smaller values).
    """
    distance_m, depth_m = float(distance_m), float(depth_m)
    pumping_rate_m3day = float(pumping_rate_m3day)
    if distance_m <= UPCONE["rw"]:
        raise ValueError(f"distance_m must exceed the well radius ({UPCONE['rw']} m)")
    if depth_m <= 0:
        raise ValueError("depth_m must be positive")
    if pumping_rate_m3day < 0:
        raise ValueError("pumping_rate_m3day must not be negative")
    if int(horizon_years) < 1:
        raise ValueError("horizon_years must be at least 1")

    zi = depth_m * (0.25 + 0.30 * math.exp(-distance_m / 1500.0))
    sim = make_upconing(nr=nr, nz=nz, b=depth_m, zi=zi,
                        z1=0.75 * depth_m, z2=0.9375 * depth_m,
                        R=distance_m, Qw=pumping_rate_m3day)

    years = np.arange(0, int(horizon_years) + 1)
    snapshot_days = years * DAYS_PER_YEAR
    _, pumped_c, _ = pumped_series(sim, snapshot_days, dt_max=dt_max_days)

    salinity = FRESH_TDS_MG_L + np.clip(pumped_c, 0.0, 1.0) * (SEA_TDS_MG_L - FRESH_TDS_MG_L)
    unsafe = np.flatnonzero(salinity > THRESHOLD_MG_L)
    years_until_unsafe = int(years[unsafe[0]]) if unsafe.size else None
    return years, salinity, THRESHOLD_MG_L, years_until_unsafe
