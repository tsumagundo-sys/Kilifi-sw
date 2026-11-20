import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swi.upconing import make_upconing, run_upconing, UPCONE

cases = [("with density, 60 m3/d", dict(Qw=60.0)),
         ("passive tracer, 60 m3/d", dict(Qw=60.0, eps=0.0)),
         ("with density, 30 m3/d", dict(Qw=30.0))]
results = {}
for name, kw in cases:
    sim = make_upconing(**kw)
    print(f"\n{name}")
    series = run_upconing(sim, dt=0.5, t_end=10.0, report=5)
    results[name] = (sim, np.array([(s[0], s[1] if s[1] is not None else np.nan, s[2]) for s in series]))

print(f"\n{'case':28s} {'t (d)':>6} {'interface z at r = 1 m':>24} {'pumped c':>9}")
for name, (sim, a) in results.items():
    for t in (2.0, 5.0, 10.0):
        i = np.argmin(np.abs(a[:, 0] - t))
        print(f"{name:28s} {a[i, 0]:6.1f} {a[i, 1]:24.2f} {a[i, 2]:9.4f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for name, (sim, a) in results.items():
    ax[0].plot(a[:, 0], a[:, 1], label=name)
    ax[1].plot(a[:, 0], a[:, 2], label=name)
ax[0].axhline(UPCONE["zi"], color="k", lw=0.6); ax[0].set_xlabel("time (days)"); ax[0].set_ylabel("interface height at r = 1 m (m)")
ax[0].legend(fontsize=8); ax[0].set_title("Upconing")
ax[1].set_xlabel("time (days)"); ax[1].set_ylabel("pumped water: fraction seawater"); ax[1].set_title("Salinity at the screen")
sim = results["with density, 60 m3/d"][0]
xy = sim.V.tabulate_dof_coordinates()
cf = ax[2].tricontourf(xy[:, 0], xy[:, 1], sim.c.x.array, levels=np.linspace(0, 1, 21), cmap="viridis")
ax[2].set_xlim(0, 30); ax[2].set_xlabel("radius (m)"); ax[2].set_ylabel("height (m)")
ax[2].set_title("Salinity after 10 days (60 m3/d, with density)")
fig.colorbar(cf, ax=ax[2], label="normalised concentration")
plt.tight_layout()
plt.savefig("results/upconing_first_scenario.png", dpi=150, bbox_inches="tight")