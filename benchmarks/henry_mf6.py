from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swi.reference import run_henry, isochlor_metrics, save_isochlors_csv

WS = Path("runs/henry_mf6/output")
WS.mkdir(parents=True, exist_ok=True)
Path("results").mkdir(exist_ok=True)

# ---- the two reference cases, with the figure ----
cases = [("classic", "Classic Henry (inflow 5.7024 m2/d)", {}),
         ("modified", "Modified Henry (half inflow, 2.851 m2/d)", {"inflow": 2.851})]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, (tag, title, kw) in zip(axes, cases):
    r = run_henry(WS / f"ws_{tag}", **kw)
    np.savez(f"results/henry_reference_{tag}.npz", c=r["c"], h=r["h"], x=r["x"], z=r["z"])
    save_isochlors_csv(r, f"results/henry_mf6_isochlors_{tag}.csv")
    cf = ax.contourf(r["x"], r["z"], r["c"], levels=np.linspace(0, 1, 21), cmap="viridis")
    cs = ax.contour(r["x"], r["z"], r["c"], levels=[0.25, 0.5, 0.75], colors="w", linewidths=1.2)
    ax.clabel(cs, fmt="%.2f", fontsize=8)
    ax.set_title(title); ax.set_xlabel("x (m)"); ax.set_aspect("equal")
    print(f"\n{title}\n  water balance: in {r['inflow_budget']:.6f}, out {-r['ghb_budget']:.6f}")
    for lvl, m in isochlor_metrics(r).items():
        print(f"  isochlor {lvl}: toe on bottom x = {m['toe_bottom_x']:.3f} m, "
              f"mid-depth x = {m['mid_depth_x']:.3f} m, meets sea face at z = {m['sea_face_z']:.3f} m")
axes[0].set_ylabel("z (m)")
fig.colorbar(cf, ax=axes, label="normalised concentration c")
plt.savefig("results/henry_mf6.png", dpi=150, bbox_inches="tight")

# ---- how much does the reference itself move? ----
print("\nSensitivity of the classic case (0.5 isochlor, toe on the bottom):")
variants = [("upstream advection, 80 x 40 (official example)", {}),
            ("TVD advection, 80 x 40", {"scheme": "TVD"}),
            ("TVD advection, 160 x 80", {"scheme": "TVD", "ncol": 160, "nlay": 80, "nstp": 1000}),
            ("upstream, run 4x longer (steady-state check)", {"perlen": 2.0, "nstp": 2000}),
            ("Henry-original diffusion 1.6295 m2/d", {"diffc": 1.6295})]
for name, kw in variants:
    r = run_henry(WS / "ws_variant", **kw)
    print(f"  {name:48s} toe x = {isochlor_metrics(r)[0.5]['toe_bottom_x']:.3f} m")