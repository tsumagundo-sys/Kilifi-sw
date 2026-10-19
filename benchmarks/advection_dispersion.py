import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from swi.analytic import ogata_banks
from swi.transport1d import solve_steady_ad_1d, solve_transient_ad_1d

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

# (1) steady boundary layer at mesh Peclet number 5
L, v, D, n = 1.0, 1.0, 0.01, 10
xf = np.linspace(0, L, 500)
ax[0].plot(xf, np.expm1(v * L / D * xf / L) / np.expm1(v * L / D), "k", label="exact")
for supg, style in [(False, "o--"), (True, "s-")]:
    x, c = solve_steady_ad_1d(n, L, v, D, 0.0, 1.0, supg=supg)
    ax[0].plot(x, c, style, label="SUPG" if supg else "Galerkin")
ax[0].set_title("Steady, 10 elements (Pe_h = 5)")
ax[0].set_xlabel("x"); ax[0].set_ylabel("c"); ax[0].legend()

# (2) transient front, coarse mesh
LT, VT, DT, TT, n = 10.0, 1.0, 0.002, 5.0, 100
xf = np.linspace(0, LT, 1000)
ax[1].plot(xf, ogata_banks(xf, TT, VT, DT), "k", label="Ogata-Banks")
for supg, style in [(False, "o--"), (True, "s-")]:
    x, c = solve_transient_ad_1d(n, n, L=LT, v=VT, D=DT, t_end=TT, supg=supg)
    ax[1].plot(x, c, style, ms=3, label="SUPG" if supg else "Galerkin")
ax[1].set_xlim(4, 6); ax[1].set_title("Front at t = 5, 100 elements")
ax[1].set_xlabel("x"); ax[1].legend()

# (3) convergence of the transient solver
ns = [100, 200, 400, 800]
hs, errs = [], []
for n in ns:
    x, c = solve_transient_ad_1d(n, n, L=LT, v=VT, D=DT, t_end=TT, supg=True)
    errs.append(np.sqrt((LT / n) * np.sum((c - ogata_banks(x, TT, VT, DT)) ** 2)))
    hs.append(LT / n)
hs, errs = np.array(hs), np.array(errs)
ax[2].loglog(hs, errs, "o-", label="SUPG + Crank-Nicolson")
ax[2].loglog(hs, errs[0] * (hs / hs[0]), "k--", label="slope 1")
ax[2].set_xlabel("h (with dt proportional to h)"); ax[2].set_ylabel("L2 error")
ax[2].set_title("Convergence to Ogata-Banks"); ax[2].legend()
ax[2].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("results/advection_dispersion.png", dpi=150)
print("errors:", errs)