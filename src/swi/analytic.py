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