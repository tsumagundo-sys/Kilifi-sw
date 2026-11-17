import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swi.well import Well, thiem_drawdown, theis_drawdown, theis_times

w = Well()
steady = w.solve_steady()
r = w.centres()[:, 0]
s_thiem = w.p["h0"] - w.cell_data(steady["h"])
print(f"Thiem: max error {np.max(np.abs(s_thiem - thiem_drawdown(r, w.p))):.2e} m; "
      f"drawdown next to the well {s_thiem.max():.2f} m")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
order = np.argsort(r)
rr = np.logspace(np.log10(w.p["rw"]), np.log10(w.p["R"]), 400)
ax[0].semilogx(rr, thiem_drawdown(rr, w.p), "k-", lw=0.8, label="Thiem (steady)")
ax[0].semilogx(r[order], s_thiem[order], "k.", ms=3)

errs = {}
for n in (60, 120, 240):
    ww = Well()
    snaps, res = ww.run_transient(theis_times(n), snapshots=(1e-2, 1e-1, 1.0))
    rc = ww.centres()[:, 0]
    errs[n] = float(np.max(np.abs((ww.p["h0"] - snaps[1.0]) - theis_drawdown(rc, 1.0, ww.p))))
    if n == 240:
        print(f"\nTheis, 242 steps (water-balance residual {max(abs(x) for x in res):.1e}):")
        print(f"  {'t (d)':>6} {'r (m)':>7} {'numerical':>10} {'Theis':>8}")
        for t in (1e-2, 1e-1, 1.0):
            s = ww.p["h0"] - snaps[t]
            for ro in (1.0, 10.0, 100.0):
                i = np.argmin(np.abs(rc - ro))
                print(f"  {t:6.2f} {rc[i]:7.2f} {s[i]:10.4f} {theis_drawdown(rc[i], t, ww.p):8.4f}")
            ax[0].semilogx(rr, theis_drawdown(rr, t, ww.p), lw=0.9, label=f"Theis, t = {t:g} d")
            o = np.argsort(rc)
            ax[0].semilogx(rc[o], s[o], ".", ms=3)

print("\nTheis max error at t = 1 d versus the number of time steps:")
for n, e in errs.items():
    print(f"  {n + 2:4d} steps: {e:.4f} m")

ax[0].set_xlabel("radius (m)"); ax[0].set_ylabel("drawdown (m)"); ax[0].invert_yaxis()
ax[0].legend(fontsize=8); ax[0].set_title("Drawdown: lines exact, dots computed")
ns = np.array(list(errs.keys())) + 2
ax[1].loglog(ns, list(errs.values()), "o-", label="computed")
ax[1].loglog(ns, errs[60] * (ns[0] / ns) , "k--", label="slope -1")
ax[1].set_xlabel("number of time steps"); ax[1].set_ylabel("max drawdown error at 1 d (m)")
ax[1].grid(True, which="both", alpha=0.3); ax[1].legend(); ax[1].set_title("Backward Euler: first order")
plt.tight_layout()
plt.savefig("results/well_drawdown.png", dpi=150, bbox_inches="tight")