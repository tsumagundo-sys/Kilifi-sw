import numpy as np
from scipy.special import erfc, erfcx


def ogata_banks(x, t, v, D, c0=1.0):
    """Ogata-Banks solution of c_t + v c_x = D c_xx on x >= 0,
    with c(x, 0) = 0 and c(0, t) = c0. Requires t > 0.
    """
    x = np.asarray(x, dtype=float)
    s = 2.0 * np.sqrt(D * t)
    z1 = (x - v * t) / s
    z2 = (x + v * t) / s
    # exp(v x / D) * erfc(z2) equals exp(-z1**2) * erfcx(z2); this form never overflows
    return 0.5 * c0 * (erfc(z1) + np.exp(-z1**2) * erfcx(z2))
def ogata_banks_flux(x, t, v, D, c0=1.0):
    """Same problem as ogata_banks, but with a flux-type inlet: v c - D c_x = v c0 at x = 0
    (the Lapidus-Amundson / Danckwerts inlet). Requires t > 0.
    """
    x = np.asarray(x, dtype=float)
    s = 2.0 * np.sqrt(D * t)
    z1 = (x - v * t) / s
    z2 = (x + v * t) / s
    term1 = 0.5 * erfc(z1)
    term2 = np.sqrt(v * v * t / (np.pi * D)) * np.exp(-z1**2)
    # exp(v x / D) * erfc(z2) rewritten as exp(-z1**2) * erfcx(z2) so it never overflows
    term3 = 0.5 * (1.0 + v * x / D + v * v * t / D) * np.exp(-z1**2) * erfcx(z2)
    return c0 * (term1 + term2 - term3)